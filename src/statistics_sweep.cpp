#include "statistics_sweep.h"

#include "bandstructure.h"
#include "constants.h"
#include "context.h"
#include "mpiHelper.h"
#include "utilities.h"
#include <algorithm>
#include <cmath>

StatisticsSweep::StatisticsSweep(Context &context,
                                 FullBandStructure *fullBandStructure)
                                            : particle(fullBandStructure != nullptr ? fullBandStructure->getParticle()
                                            : Particle(Particle::phonon)),
                          isDistributed(fullBandStructure != nullptr
                        ? fullBandStructure->getIsDistributed()
                        : false) {

  Kokkos::Profiling::pushRegion("StatisticsSweep constructor");

  dimensionality = context.getDimensionality();

  Eigen::VectorXd temperatures = context.getTemperatures();
  nTemp = int(temperatures.size());
  if (nTemp == 0) {
    double minTemperature = context.getMinTemperature();
    double maxTemperature = context.getMaxTemperature();
    double deltaTemperature = context.getDeltaTemperature();

    if (std::isnan(minTemperature) || std::isnan(maxTemperature) || std::isnan(deltaTemperature)) {
      Error("Temperatures haven't been set in user input");
    }

    int i = 0;
    while (minTemperature <= maxTemperature) {
      temperatures.conservativeResize(i + 1);
      temperatures(i) = minTemperature;
      minTemperature += deltaTemperature;
      ++i;
    }
    nTemp = int(temperatures.size());
  }

  if (particle.isPhonon()) {
    nDop = 1;
    nChemPot = 1;
    numCalculations = nTemp * std::max(nChemPot, nDop);
    infoCalculations = Eigen::MatrixXd::Zero(numCalculations, 3);
    for (int it = 0; it < nTemp; it++) {
      double temp = temperatures(it);
      infoCalculations(it, 0) = temp;
      // note: the other two columns are set to zero above
    }

  } else {// isElectron()
    // in this case, the class is more complicated, as it is tasked with
    // the calculation of the chemical potential or the doping
    // so, we first load parameters to compute these quantities
    bool hasSpinOrbit = context.getHasSpinOrbit();
    if (hasSpinOrbit) {
      spinFactor = 1.;
    } else {// count spin degeneracy
      spinFactor = 2.;
    }

    volume = fullBandStructure->getPoints().getCrystal().getVolumeUnitCell();

    // flatten the energies (easier to work with), using getNumPoints for local # of points
    numBands = fullBandStructure->getNumBands();
    std::vector<double> energies(numBands * fullBandStructure->getNumPoints());

    // this is written to handle a distributed band structure. It is important
    // to use the getStateIndices method, because getEnergy(stateIndex) expects
    // a global energies idx, and looping over getNumStates will only cover
    // [0,numLocalStates]. getStateIndices provides a list of global state
    // indices which belong to this process.
    auto stateList = fullBandStructure->getLocalEnergyStateIndices();
    #pragma omp parallel for
    for (int is = 0; is < fullBandStructure->getNumStates(); is++) {
      auto isk = std::get<0>(stateList[is]);
      auto isb = std::get<1>(stateList[is]);
      energies[is] = fullBandStructure->getEnergy(isk, isb);
    }

    // full # of points in grid
    numPoints = fullBandStructure->getNumPoints(true);

    // determine ground state properties
    // i.e. we define the number of filled bands and the fermi energy
    occupiedStates = context.getNumOccupiedStates();

    // fermi level is set, but not occupied states
    if (std::isnan(occupiedStates)) { // || !std::isnan(fermiLevel)) {
      // in this case we try to comint mapute it from the Fermi-level
      fermiLevel = context.getFermiLevel();
      if (std::isnan(fermiLevel)) {
        Error("Must provide either the Fermi level or the number of"
              " occupied states");
      }
      occupiedStates = numElec(fermiLevel, 0., energies);

    } else {

      // TODO we would need to change this for a spin pol calculation !
      occupiedStates /= spinFactor;

      // initial guess for chemical potential will be Ef
      // if distributed, all processes need this guess
      {
        // calculate mean of distributed energies
        // use it as an initial guess for fermi level
        double eSum = std::accumulate(energies.begin(), energies.end(), 0.);
        if (isDistributed) mpi->allReduceSum(&eSum);
        fermiLevel = eSum / double(numBands * numPoints);
      }
      // refine this guess at zero temperature and zero doping
      fermiLevel = findChemicalPotentialFromDoping(0., 0., energies);
    }

    // load input sweep parameters
    Eigen::VectorXd dopings = context.getDopings();
    Eigen::VectorXd chemicalPotentials = context.getChemicalPotentials();

    nChemPot = int(chemicalPotentials.size());
    nDop = int(dopings.size());

    // if chemical potentials and dopings are not supplied,
    // check for a min/max mu and dmu energy spacing in the input file
    if ((nDop == 0) && (nChemPot == 0)) {

      double minChemicalPotential = context.getMinChemicalPotential();
      double maxChemicalPotential = context.getMaxChemicalPotential();
      double deltaChemicalPotential = context.getDeltaChemicalPotential();

      if (std::isnan(minChemicalPotential) || std::isnan(maxChemicalPotential) || std::isnan(deltaChemicalPotential)) {
        Error("Didn't find chemical potentials or doping in input");
      }
      // set up energy grid of chemical potentials between min and max,
      // spaced by dmu
      int i = 0;
      while (minChemicalPotential <= maxChemicalPotential) {
        chemicalPotentials.conservativeResize(i + 1);
        chemicalPotentials(i) = minChemicalPotential;
        minChemicalPotential += deltaChemicalPotential;
        ++i;
      }
      nChemPot = int(chemicalPotentials.size());
    }

    // now have two cases:
    // if doping is passed in input, compute chemical potential
    // or vice versa

    Eigen::MatrixXd calcTable(nTemp * std::max(nChemPot, nDop), 3);
    calcTable.setZero();

    // in this case, I have dopings, and want to find chemical potentials
    if (nChemPot == 0) {
      nChemPot = nDop;
      for (int it = 0; it < nTemp; it++) {
        for (int id = 0; id < nDop; id++) {
          double temp = temperatures(it);
          double doping = dopings(id);
          double chemPot = findChemicalPotentialFromDoping(doping, temp, energies);

          int iCalc = compress2Indices(it, id, nTemp, nDop);
          calcTable(iCalc, 0) = temp;
          calcTable(iCalc, 1) = chemPot;
          calcTable(iCalc, 2) = doping;
        }
      }

      // in this case, I have chemical potentials
    } else if (nDop == 0) {
      nDop = nChemPot;

      for (int it = 0; it < nTemp; it++) {
        for (int imu = 0; imu < nChemPot; imu++) {
          double temp = temperatures(it);
          double chemPot = chemicalPotentials(imu);
          double doping = findDopingFromChemicalPotential(chemPot, temp, energies);

          int iCalc = compress2Indices(it, imu, nTemp, nChemPot);
          calcTable(iCalc, 0) = temp;
          calcTable(iCalc, 1) = chemPot;
          calcTable(iCalc, 2) = doping;
        }
      }
    }

    // clean memory
    energies.resize(0);
    // save potentials and dopings
    infoCalculations = calcTable;
    numCalculations = int(calcTable.rows());
  }
  printInfo();
  Kokkos::Profiling::popRegion();
}

double StatisticsSweep::numElec(const double &chemPot, const double &temp, const std::vector<double>& energies) {

  // numElec = 1/NK \sum_\mu FermiDirac(\mu) - N
  double numElec = 0.;
  int numStates = int(energies.size());

  #pragma omp parallel for reduction(+:numElec)
  for (int is = 0; is < numStates; is++) {
    //double x = energies[is];
    numElec += particle.getPopulation(energies[is], temp, chemPot);
  }
  numElec /= double(numPoints);

  // in the distributed case, this needs to be summed over all processes,
  // and also needs to be available to all processes for calculation of next
  // iteration's chem potential
  if (isDistributed) mpi->allReduceSum(&numElec);
  return numElec;
}

double
StatisticsSweep::findChemicalPotentialFromDoping(const double &doping,
                                                 const double &temperature, const std::vector<double>& energies) {
  // given the carrier concentration, finds the fermi energy
  // temperature is set inside glob
  // To find fermi energy, I must find the root of \sum_s f(s) - N = 0
  // the root is found with a bisection algorithm
  // Might be numerically unstable for VERY small doping concentration

  // numElectronsDoped is the total number of electrons in the unit cell
  // numElectrons is the number of electrons in the unit cell before doping
  // doping > 0 means p-doping (fermi level in the valence band)

  numElectronsDoped = occupiedStates - doping * volume * pow(distanceBohrToCm, 3) / spinFactor;

  std::cout << "num el doped " << numElectronsDoped << std::endl;

  // bisection method: I need to find the root of N - \int fermi dirac = 0
  // initial guess
  double chemicalPotential = fermiLevel;

  // Corner cases
  // if numElectronsDoped > numBands, it's a non-valid doping
  if (numElectronsDoped > float(numBands)) {
    Error("The requested number of occupied states is larger than the "
          "bands present in the Hamiltonian.\n"
          "numBands: " + std::to_string(numBands) + " numElectrons: " + std::to_string(numElectronsDoped)
          + "\nThis likely means you've selected a non-physical doping value, such as\n"
          "a very small doping for a metal, or you didn't Wannierize enough bands."
          "\nThis can also happen if you had bands under your disentanglement window which\n"
          "were not excluded using exclude_bands in Wannier90.\nSee a note about this in the elphWannier tutorial.");
  }
  if (numElectronsDoped < 0.) {
    Error("The number of occupied states is negative!");
  }

  // if we are looking for the fermi level at T=0 and n=0, we have a corner case
  // when we have completely empty bands or completely full bands.
  if (doping == 0. && temperature == 0.) {// case of computing fermi level

    std::cout << "doping temperature " <<std::endl;

    if (numElectronsDoped == 0.) {
      if(energies.size() > 0) fermiLevel = *min_element(energies.begin(), energies.end());
      return fermiLevel;
    } else if (numElectronsDoped == float(numBands)) {
      if(energies.size() > 0) fermiLevel = *max_element(energies.begin(), energies.end());
      return fermiLevel;
    }
  }

  double mu_X1 = 0, mu_X2 = 0;
  // if this is a weird case where this processor has zero
  // states, the below lines will cause a seg fault
  if(energies.size() > 0) {
    // I choose the following (generous) boundaries
    mu_X1 = *min_element(energies.begin(), energies.end()) - 1.;
    mu_X2 = *max_element(energies.begin(), energies.end()) + 1.;
    // note: +-1 Ry = 13 eV should work for most dopings and temperatures,
    // even in corner cases
  }

  // if energies are distributed, each process needs to have the global
  // minimum and maximum of the energies. These are guesses for mu
  if (isDistributed) {
    mpi->allReduceMin(&mu_X1);
    mpi->allReduceMax(&mu_X2);
  }
  double nElec_Y1 = numElectronsDoped - numElec(mu_X1, temperature, energies);
  double nElec_Y2 = numElectronsDoped - numElec(mu_X2, temperature, energies);

  // check if starting values are bad
  if (sgn(nElec_Y1) == sgn(nElec_Y2)) {
    Error("Something is wrong with the boundary limits for mu determination bisection method.");
  }

  for (int iter = 0; iter < maxIter; iter++) {
    if (mpi->mpiHead() && iter == maxIter - 1) {
      Error("Max iteration reached without finding mu.");
    }
    // x value is midpoint of prior values
    double mu_X_mid = (mu_X1 + mu_X2) / 2.;
    double nElec_Y_mid = numElectronsDoped - numElec(mu_X_mid, temperature, energies);

    // exit condition: the guess is exact or didn't change much
    if ((nElec_Y_mid == 0.) || (abs(mu_X2 - mu_X1) < precision)) {
      chemicalPotential = mu_X_mid;
      break;
    }

    // check the sign
    if (sgn(nElec_Y_mid) == sgn(nElec_Y1)) {
      mu_X1 = mu_X_mid;
    } else {
      mu_X2 = mu_X_mid;
    }
  }
  return chemicalPotential;
}

double StatisticsSweep::findDopingFromChemicalPotential(
    const double &chemicalPotential, const double &temperature, const std::vector<double>& energies) {

  // here we save doping in 1/cm^3 because doping is never used
  // internally for calculations, with the exception of converting sigma->mu at the very end.
  // this is only for printing to file later.

  double doping = (occupiedStates - numElec(chemicalPotential, temperature, energies));
  doping *= spinFactor / volume / pow(distanceBohrToCm, 3);
  return doping;
}

CalcStatistics StatisticsSweep::getCalcStatistics(const int &index) {
  CalcStatistics sc = {};
  sc.temperature = infoCalculations(index, 0);
  sc.chemicalPotential = infoCalculations(index, 1);// chemical potential
  sc.doping = infoCalculations(index, 2);           // doping
  return sc;
}

CalcStatistics
StatisticsSweep::getCalcStatistics(const TempIndex &iTemp,
                                   const ChemPotIndex &iChemPot) {
  int index = compress2Indices(iTemp.get(), iChemPot.get(), nTemp, nChemPot);
  return getCalcStatistics(index);
}

int StatisticsSweep::getNumCalculations() const { return numCalculations; }

int StatisticsSweep::getNumChemicalPotentials() const { return nChemPot; }

int StatisticsSweep::getNumTemperatures() const { return nTemp; }

void StatisticsSweep::printInfo() {
  if (!mpi->mpiHead()) return;
  std::cout << "\n";
  std::cout << "Statistical parameters for the calculation\n";

  if (particle.isElectron()) {
    std::cout << "Fermi level: " << fermiLevel * energyRyToEv << " (eV)"  << std::endl;
    std::cout << "Index, temperature, chemical potential, doping concentration\n";
  } else {
    std::cout << "Index, temperature\n";
  }

  for (int iCalc = 0; iCalc < numCalculations; iCalc++) {
    double temp = infoCalculations(iCalc, 0);
    double chemPot = infoCalculations(iCalc, 1);
    double doping = infoCalculations(iCalc, 2);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "iCalc = " << iCalc << ", T = " << temp * temperatureAuToSi
              << " (K)";
    if (particle.isPhonon()) {
      std::cout << "\n";
    } else {
      std::cout << ", mu = " << chemPot * energyRyToEv << " (eV)"
                << ", n = " << std::scientific
                << doping << " (cm^-3)" << std::endl;
    }
  }
  std::cout << std::endl;
}

void StatisticsSweep::calcNumFreeCarriers(BaseBandStructure* bandStructure) {

  // this doesn't make sense for phonons
  if(particle.isPhonon()) { return; }
  if(bandStructure->getIsDistributed()) {
    DeveloperError("Cannot calc nFreeCarriers for a distributed band structure.");
  }

  if(mpi->mpiHead()) std::cout << "Number of free carriers which contribute to conduction:\n" << std::endl;

  // Parallelize over states -- this is a quick calculation, so for
  // now, not worried about rotating velocities to use symmetries
  std::vector<size_t> states = bandStructure->parallelStateIterator();
  double Nk = bandStructure->getPoints().getNumPoints();

  for (int iCalc = 0; iCalc < numCalculations; iCalc++) {

    double kBT = infoCalculations(iCalc, 0);
    double chemPot = infoCalculations(iCalc, 1);
    Eigen::Matrix3d nFreeCarriers;
    nFreeCarriers.setZero();

    //#pragma omp parallel shared(kBT, chemPot, nFreeCarriers)
    for (int is = 0; is < int(states.size()); is++) {

      // is is the index of the local state in the states list
      StateIndex sIdx(states[is]);
      Eigen::Vector3d vel = bandStructure->getGroupVelocity(sIdx);
      double en = bandStructure->getEnergy(sIdx);
      double ffm1 = particle.getPopPopPm1(en, kBT, chemPot);

      for (int i = 0; i < dimensionality; i++) {
        for (int j = 0; j < dimensionality; j++) {
          nFreeCarriers(i,j) += ffm1 * vel(i) * vel(j);
        }
      }
    }
    mpi->allReduceSum(&nFreeCarriers);

    // normalize properly
    // n = g m_e/V Nk kBT sum_states f(f-1) v_a v_b
    nFreeCarriers *= spinFactor / (volume * Nk * kBT);

    // convert to SI and print, as this is not used otherwise
    nFreeCarriers *= 1./( std::pow(distanceBohrToCm, dimensionality)) * electronMassSi * velocityRyToSi * velocityRyToSi /  (energyRyToEv*electronVoltSi);

    if(mpi->mpiHead()) {
      std::cout << std::fixed << std::setprecision(6);
      std::cout << "iCalc = " << iCalc << ", T = " << kBT * temperatureAuToSi << " (K)\n";
      std::cout << std::scientific << std::setprecision(6);
      std::cout << nFreeCarriers << "\n" << std::endl;
    }
  }
}

