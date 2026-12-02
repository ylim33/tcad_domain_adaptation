* ==============================================================================
* Synopsys Sentaurus Device (SDevice) — SOURCE DOMAIN (Fast Classical DD)
* Role in PR-CDAN: Generates abundant low-cost source-domain (D_S) training data
*                  without quantum potential, interface traps, or contact R_sd.
* ==============================================================================

File {
    Grid      = "gaa_nanosheet_msh.tdr"
    Parameter = "sdevice.par"
    Plot      = "source_dd_des.tdr"
    Current   = "source_dd_des.plt"
    Output    = "source_dd_des.log"
}

Electrode {
    { Name="source" Voltage=0.0 }
    { Name="drain"  Voltage=0.0 }
    { Name="gate"   Voltage=0.0 Workfunction=4.46 }
}

Physics {
    Temperature = 300
    Mobility( PhuMob HighFieldSaturation( GradQuasiFermi ) )
    Recombination( SRH( DopingDependence ) )
}

Plot {
    Potential eDensity hDensity ElectricField/Vector eCurrent/Vector SpaceCharge
}

Math {
    Extrapolate Derivatives RelErrControl
    Iterations = 20 Method = ILS
}

Solve {
    Coupled { Poisson }
    Coupled { Poisson Electron Hole }
    Quasistationary( InitialStep=0.1 MaxStep=0.25 Goal { Name="drain" Voltage=0.70 } )
        { Coupled { Poisson Electron Hole } }
    NewCurrentFile="src_dd_idvgs_"
    Quasistationary( InitialStep=0.025 MaxStep=0.05 Goal { Name="gate" Voltage=0.80 } )
        { Coupled { Poisson Electron Hole } }
}
