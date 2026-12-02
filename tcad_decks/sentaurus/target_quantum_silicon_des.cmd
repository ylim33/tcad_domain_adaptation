* ==============================================================================
* Synopsys Sentaurus Device (SDevice) — TARGET DOMAIN (Quantum + Real Silicon)
* Role in PR-CDAN: High-fidelity target domain (D_T) including:
*   1) Modified Local Density / Density-Gradient Quantum Confinement
*   2) Si/HfO2 Interface Trap Density (D_it = 1.8e12 cm^-2 eV^-1)
*   3) Lombardi Surface Roughness Mobility + S/D Contact Resistance (115 Ohm*um)
* ==============================================================================

File {
    Grid      = "gaa_nanosheet_msh.tdr"
    Parameter = "sdevice.par"
    Plot      = "target_quantum_des.tdr"
    Current   = "target_quantum_des.plt"
    Output    = "target_quantum_des.log"
}

Electrode {
    { Name="source" Voltage=0.0 Resistance=57.5 }
    { Name="drain"  Voltage=0.0 Resistance=57.5 }
    { Name="gate"   Voltage=0.0 Workfunction=4.46 }
}

Physics {
    Temperature = 300
    Fermi
    EffectiveIntrinsicDensity( OldSlotboom )
    eQuantumPotential( AutoOrientation )
    Mobility(
        PhuMob
        Enormal( Lombardi )
        HighFieldSaturation( GradQuasiFermi )
    )
    Recombination( SRH( DopingDependence ) Auger Band2Band( Model=Hurkx ) )
}

Physics ( MaterialInterface = "Silicon/HfO2" ) {
    Traps (
        ( Acceptor Level fromCondBand Conc=1.8e12 EnergyMid=0.25 EnergySig=0.10 )
    )
}

Plot {
    Potential eDensity hDensity eQuantumPotential
    ElectricField/Vector eCurrent/Vector ConductionBandEnergy
}

Math {
    Extrapolate Derivatives RelErrControl
    Digits = 5 Iterations = 30 Method = ILS(set=5)
}

Solve {
    Coupled( Iterations=100 LineSearchDamping=1e-4 ) { Poisson eQuantumPotential }
    Coupled { Poisson Electron Hole eQuantumPotential }
    Quasistationary( InitialStep=0.05 MaxStep=0.10 Goal { Name="drain" Voltage=0.70 } )
        { Coupled { Poisson Electron Hole eQuantumPotential } }
    NewCurrentFile="tgt_qm_idvgs_"
    Quasistationary( InitialStep=0.02 MaxStep=0.05 Goal { Name="gate" Voltage=0.80 } )
        {
            Coupled { Poisson Electron Hole eQuantumPotential }
            Plot( FilePrefix="tgt_qm_snap" Time=(0.0; 0.5; 1.0) NoOverwrite )
        }
}
