#include "statistics_sweep.h"
#include "constants.h"
#include "gtest/gtest.h"
#include "qe_input_parser.h"

TEST(statisticsSweep, muFindingTest) {

  Context context;
  context.setElectronH0Name("../test/data/666_si_tb.dat");
  context.setUseSymmetries(true);
  context.setNumOccupiedStates(8.);
  context.setTemperatures(Eigen::VectorXd{{300./temperatureAuToSi}});
  context.setDopings(Eigen::VectorXd{{0.}}); 

  // setup crystal input
  Eigen::MatrixXd atomicPositions(2,3);
  atomicPositions.row(0) << 0., 0., 0.;
  atomicPositions.row(1) << 1.34940, 1.34940, 1.34940;
  context.setInputAtomicPositions(atomicPositions);
  context.setInputAtomicSpecies(Eigen::VectorXi{{0,0}});
  context.setInputSpeciesNames({"Si"});

  // read electron hamiltonian
  auto [crystal,electronH0] = QEParser::parseElHarmonicWannier(context);
  Points points(crystal, {15,15,15});

  bool withVelocities = false, withEigenvectors = false, isDistributed = true;
  auto fullBandStructure = electronH0.populate(points, withVelocities,
                                   withEigenvectors, isDistributed);
  StatisticsSweep statSweep(context, &fullBandStructure);

  // energies local to this process
  std::vector<double> energies(fullBandStructure.getNumBands() * fullBandStructure.getNumPoints());
  auto stateList = fullBandStructure.getLocalEnergyStateIndices();
  for (int is = 0; is < fullBandStructure.getNumStates(); is++) {
    auto [isk, isb] = stateList[is];
    energies[is] = fullBandStructure.getEnergy(isk, isb);
  }

  // check zero T and zero doping gives back fermi level 
  double eFermi = statSweep.findChemicalPotentialFromDoping(0., 0., energies);
  ASSERT_NEAR(eFermi, 6.368436 / energyRyToEv, 1e-4); 

  // check num electrons at Efermi is num occupied states -- where num occ states is per spin channel for no spin
  double numElec = statSweep.numElec(eFermi ,0., energies);
  ASSERT_EQ(numElec, 8./2);

  // check that zero T + Fermi level gives back 0 doping 
  ASSERT_EQ(statSweep.findDopingFromChemicalPotential(eFermi, 0., energies), 0.); 

  // Checks at finite temperature and doping  -------------------------------
  double doping = 1e18; 
  double temp = 300./temperatureAuToSi; 

  double mu = statSweep.findChemicalPotentialFromDoping(doping, temp, energies);
  ASSERT_NEAR(mu, 0.466589, 1e-4); 

  // check that zero T + Fermi level gives back 0 doping 
  ASSERT_NEAR(statSweep.findDopingFromChemicalPotential(mu, temp, energies), doping, 1e14); 

}
