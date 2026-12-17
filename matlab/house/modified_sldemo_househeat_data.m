%   SLDEMO_HOUSEHEAT_DATA
%   This script runs in conjunction with the "sldemo_househeat"
%   house thermodynamics example. Note that time is given in units of hours

%   Copyright 1990-2012 The MathWorks, Inc.

% -------------------------------
% Problem constant
% -------------------------------
% converst radians to degrees
r2d = 180/pi;
% -------------------------------
% Define the house geometry
% -------------------------------
% House length = 30 m
lenHouse = 30;
% House width = 10 m
widHouse = 10;
% House height = 4 m
htHouse = 4;
% Roof pitch = 40 deg
pitRoof = 40/r2d;
% Number of windows = 6
numWindows = 6;
% Height of windows = 1 m
htWindows = 1;
% Width of windows = 1 m
widWindows = 1;
windowArea = numWindows*htWindows*widWindows;
wallArea = 2*lenHouse*htHouse + 2*widHouse*htHouse + ...
           2*(1/cos(pitRoof/2))*widHouse*lenHouse + ...
           tan(pitRoof)*widHouse - windowArea;
% -------------------------------
% Define the type of insulation used
% -------------------------------
% Glass wool in the walls, 0.2 m thick
% k is in units of J/sec/m/C - convert to J/hr/m/C multiplying by 3600
kWall = 0.038*3600;   % hour is the time unit 
LWall = .2;
RWall = LWall/(kWall*wallArea); 
% Glass windows, 0.01 m thick
kWindow = 0.78*3600;  % hour is the time unit
LWindow = .01;
RWindow = LWindow/(kWindow*windowArea);
% -------------------------------
% Determine the equivalent thermal resistance for the whole building
% -------------------------------
Req = RWall*RWindow/(RWall + RWindow);
% c = cp of air (273 K) = 1005.4 J/kg-K
c = 1005.4; 
% -------------------------------
% Enter the temperature of the heated air
% -------------------------------
% The air exiting the heater has a constant temperature which is a heater
% property. THeater = 50 deg C
THeater = 50;
% Air flow rate Mdot = 1 kg/sec = 3600 kg/hr
Mdot = 3600;  % hour is the time unit 
% -------------------------------
% Determine total internal air mass = M
% -------------------------------
% Density of air at sea level = 1.2250 kg/m^3
densAir = 1.2250;
M = (lenHouse*widHouse*htHouse+tan(pitRoof)*widHouse*lenHouse)*densAir;
% -------------------------------
% Enter the cost of electricity and initial internal temperature
% -------------------------------
% Assume the cost of electricity is $0.09 per kilowatt/hour
% Assume all electric energy is transformed to heat energy
% 1 kW-hr = 3.6e6 J
% cost = $0.09 per 3.6e6 J
cost = 0.09/3.6e6;
% TinIC = initial indoor temperature = 20 deg C
TinIC = 20;

%% Human adaptive constants
% -------------------------------
% Enter human specs
% -------------------------------
% Resiratory minute volume Vdot = Vt x f
% (Vdot = 500ml x  12 breaths/m = 6000ml/m = 360l/hr)
%(https://www.sciencedirect.com/topics/agricultural-and-biological-sciences/respiratory-minute-volume)
% normal resting = 5-8 l/m = 300-480 l/hr
% light activities = 12 l/m = 730 l/hr
% moderate execrise = 40-60 l/m = 2400-3600 l/hr
% Exhaled breath temperature (34 deg C) (EBT)
EBT =  34;  % EBT
% Resiratory minute volume Vdot
Vdot = 360; % hour is the time unit

% load random number generator for reproduceable generator 
generator = rng(0,'twister');
save('generator.mat','generator')
generator = load('generator.mat');

% % define the predicted mean vote (PMV) states of the human 
% Cold = 3;
% Cool = -2;
% Slightly_Cool = -1;
% Neutral = 0; 
% Slightly_Warm = 1;
% Warm = 2;
% Hot = 3;

% %-------------------------------
% % Learning constants
% %-------------------------------
% % define constant reward per state depends on how far it is from nominal
% R_Cold = 25;
% R_Cool = 50;
% R_Slightly_Cool = 75;
% R_Neutral = 100;
% R_Slightly_Warm = 75;
% R_Warm = 50;
% R_Hot = 25;
% 
% % Nominal State
% Nominal_State = Neutral; 

% % human response time to feel change in temperature
% responsetime = 8; % 7 minutes on average
% 
% % learning parameters 
% timeHorizon                     = 10; % 10 minutes     
% epsilonGreedy                   = 0.1;    
% stepSizeAlpha                   = 0.5;    
% gammaDiscountRate               = 0.7;    
% overlapWindow                   = 2; % 2 minutes of overlap

% % temperature - air vapour pressure table
% Temp_keySet = {66, 68, 70, 72, 74, 76};
% Pa_valueSet = [2.183, 2.339, 2.505, 2.681, 2.867, 3.065];
% temp_pa = containers.Map(Temp_keySet,Pa_valueSet);
% 
% 
% % Metabolic rate with respect to activity
% % Stress increase Metabolic rate in general 
% % https://www.engineeringtoolbox.com/met-metabolic-rate-d_733.html
% 
%  
% activity_keySet = { Other, ... % just a default 
%     Sleeping, ...
%     SeatedRelaxed, ...
%     StandingAtRest, ...
%     StandingLightActivity, ...
%     LightDomesticWork, ...
%     StandingMediumActivity, ... 
%     WashingDishesStanding, ...
%     Running
%     };
% metRate_valueSet = [115, 46, 58, 70, 93, 100, 116, 145, 550];
% activity_met = containers.Map(activity_keySet, metRate_valueSet);

NotHome = 10;

% -------------------------------
% Area
% -------------------------------
% windowArea = 6; %(m^2)
% wallArea = 960.8977; %(m^2) 

