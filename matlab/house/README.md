# House thermal model

- **Primary model:** `House_Model_03_02_2023.slx`
- **Parameters:** `modified_sldemo_househeat_data.m` (run/load in MATLAB before simulating)
- **RNG:** `generator.mat`

Based on MathWorks `sldemo_househeat`, extended with cooling and human heat sources.

Configure the Simulink TCP/IP client to connect to `localhost:8081` where the FAIRO Python controller is listening.
