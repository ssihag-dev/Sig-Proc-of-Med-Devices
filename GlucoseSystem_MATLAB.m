% =========================================================================
% Glucose-Insulin Dynamic Model Simulation (Questions 7 - 10)
% =========================================================================

% Simulation Parameters
dt = 0.1;           % Time step (min)
t_end = 300;        % Total simulation time (min)
time = 0:dt:t_end;  % Time array
N = length(time);

% Pre-allocate storage arrays
Q_nd = zeros(1, N); G_nd = zeros(1, N); I_nd = zeros(1, N);
Q_d  = zeros(1, N); G_d  = zeros(1, N); I_d  = zeros(1, N);

% Initial Conditions
Q_nd(1) = 0.0; G_nd(1) = 80.0;  I_nd(1) = 8.25;   % Non-Diabetic
Q_d(1)  = 0.0; G_d(1)  = 130.0; I_d(1)  = 14.67;  % Diabetic

% Non-Diabetic Model Parameters
beta_nd = 20.0; eta_nd = 4.086; gam_nd = 40.0; R0_nd = 2.1;
E_nd = 1e-3;    S_nd   = 3.06e-3; kq_nd = 0.098; Imax_nd = 0.28;
alpha_nd = 1e4; ki_nd  = 0.01;

% Diabetic Model Parameters
beta_d = 10.0;  eta_d = 4.641;  gam_d = 25.0;  R0_d = 2.5;
E_d = 2.5e-3;   S_d   = 1.14e-3; kq_d = 0.026;  Imax_d = 0.93;
alpha_d = 1e4;  ki_d  = 0.06;

% --- SIMULATION LOOP (EULER METHOD) FOR QUESTIONS 7 - 9 --- 
for k = 1:(N - 1)
    t = time(k);
    
    % Add meal "input" (3 pts)
    % 15g = 15,000 mg over 15 min = 1000 mg/min ---
    if (t >= 0.0 && t <= 15.0)
        D = 15000.0 / 15.0;  % 1000 mg/min
    else
        D = 0.0;
    end

    % --- Non-Diabetic Equations ---
    dQ_nd = (-beta_nd * Q_nd(k) + eta_nd * D) / (gam_nd^2 + Q_nd(k)^2);
    dG_nd = R0_nd - (E_nd + S_nd * I_nd(k)) * G_nd(k) + kq_nd * Q_nd(k);
    dI_nd = (Imax_nd * G_nd(k)^2) / (alpha_nd + G_nd(k)^2) - ki_nd * I_nd(k);

    % Euler Update
    Q_nd(k+1) = Q_nd(k) + dQ_nd * dt;
    G_nd(k+1) = G_nd(k) + dG_nd * dt;
    I_nd(k+1) = I_nd(k) + dI_nd * dt;

    % --- Diabetic Equations ---
    dQ_d = (-beta_d * Q_d(k) + eta_d * D) / (gam_d^2 + Q_d(k)^2);
    dG_d = R0_d - (E_d + S_d * I_d(k)) * G_d(k) + kq_d * Q_d(k);
    dI_d = (Imax_d * G_d(k)^2) / (alpha_d + G_d(k)^2) - ki_d * I_d(k);

    % Euler Update
    Q_d(k+1) = Q_d(k) + dQ_d * dt;
    G_d(k+1) = G_d(k) + dG_d * dt;
    I_d(k+1) = I_d(k) + dI_d * dt;
end

% --- PLOTTING (Questions 7 - 9 Baseline Figure) ---
figure('Name', 'Questions 7-9 Baseline Models', 'Color', [1 1 1], 'Position', [100 100 700 600]);

% Intestinal Glucose (Q)
subplot(3,1,1);
plot(time, Q_nd, 'b-', 'LineWidth', 2); hold on;
plot(time, Q_d,  'r--', 'LineWidth', 2);
ylabel('Q (mg/dL)'); title('Intestinal Glucose (Q)');
legend('Non-Diabetic', 'Diabetic'); grid on;

% Blood Glucose (G)
subplot(3,1,2);
plot(time, G_nd, 'b-', 'LineWidth', 2); hold on;
plot(time, G_d,  'r--', 'LineWidth', 2);
ylabel('G (mg/dL)'); title('Blood Glucose Concentration (G)');
legend('Non-Diabetic', 'Diabetic'); grid on;

% Plasma Insulin (I)
subplot(3,1,3);
plot(time, I_nd, 'b-', 'LineWidth', 2); hold on;
plot(time, I_d,  'r--', 'LineWidth', 2);
xlabel('Time (min)'); ylabel('I (\muU/mL)'); title('Plasma Insulin Concentration (I)');
legend('Non-Diabetic', 'Diabetic'); grid on;

% =========================================================================
% QUESTION 10: Diabetic Model under 4 Insulin Intervention Strategies
% =========================================================================

% Pre-allocating storage matrices for 4 scenarios
G_q10 = zeros(4, N);
I_q10 = zeros(4, N);
unit_scale = 10.0; % Scaling factor for exogenous insulin delivery

% Bolus control (3 pts)
for scenario = 1:4
    % Initial Diabetic conditions
    Q = 0.0; G = 130.0; I = 14.67;
    G_q10(scenario, 1) = G;
    I_q10(scenario, 1) = I;

    for k = 1:(N - 1)
        t = time(k);

        % Meal input: 15g over 15 min
        if (t >= 0.0 && t <= 15.0)
            D = 15000.0 / 15.0;
        else
            D = 0.0;
        end

        % --- QUESTION 10 INSULIN CONTROL LOGIC ---
        u_ins = 0.0;

        switch scenario
            case 1 % 1 bolus (15 units) at start of meal (t = 0 min)
                if (t >= 0.0 && t < 1.0)
                    u_ins = 15.0 * unit_scale;
                end

            case 2 % 1 bolus (15 units) after meal (t = 30 min)
                if (t >= 30.0 && t < 31.0)
                    u_ins = 15.0 * unit_scale;
                end

            case 3 % 1 bolus before (t=0) + 1 corrective bolus after (t=60 min)
                if (t >= 0.0 && t < 1.0) || (t >= 60.0 && t < 61.0)
                    u_ins = 15.0 * unit_scale;
                end

            case 4 % 1 bolus before (15U at t=0) + basal rate (0.5 U/hr)
                if (t >= 0.0 && t < 1.0)
                    u_ins = 15.0 * unit_scale;
                end
                u_ins = u_ins + (0.5 / 60.0) * unit_scale; % continuous basal
        end

        % Diabetic Differential Equations with Exogenous Insulin (u_ins)
        dQ = (-beta_d * Q + eta_d * D) / (gam_d^2 + Q^2);
        dG = R0_d - (E_d + S_d * I) * G + kq_d * Q;
        dI = (Imax_d * G^2) / (alpha_d + G^2) - ki_d * I + u_ins;

        % Euler Integration Step
        Q = Q + dQ * dt;
        G = G + dG * dt;
        I = I + dI * dt;

        G_q10(scenario, k+1) = G;
        I_q10(scenario, k+1) = I;
    end
end

% --- PLOTTING (Question 10 Scenarios Figure) ---
figure('Name', 'Question 10 - Diabetic Model Controls', 'Color', [1 1 1], 'Position', [800 100 800 650]);

subplot(2,1,1);
plot(time, G_q10(1,:), 'b-',  'LineWidth', 2); hold on;
plot(time, G_q10(2,:), 'r--', 'LineWidth', 2);
plot(time, G_q10(3,:), 'm-.', 'LineWidth', 2);
plot(time, G_q10(4,:), 'k:',  'LineWidth', 2.5);
yline(70, 'g--', 'Hypoglycemia Threshold (70 mg/dL)', 'LineWidth', 1.5);
ylabel('G (mg/dL)'); title('Question 10: Diabetic Blood Glucose under Bolus/Basal Strategies');
legend('1) Bolus at Start (15U)', ...
    '2) Bolus After Meal (15U)', ...
    '3) Bolus Before (15U) + Corrective (15U)', ...
    '4) Bolus Before (15U) + Basal (0.5U/hr)', ...
    'Location', 'northeast');
grid on;

subplot(2,1,2);
plot(time, I_q10(1,:), 'b-',  'LineWidth', 2); hold on;
plot(time, I_q10(2,:), 'r--', 'LineWidth', 2);
plot(time, I_q10(3,:), 'm-.', 'LineWidth', 2);
plot(time, I_q10(4,:), 'k:',  'LineWidth', 2.5);
xlabel('Time (min)'); ylabel('I (\muU/mL)'); title('Plasma Insulin Concentration');
legend('Scenario 1', 'Scenario 2', 'Scenario 3', 'Scenario 4', 'Location', 'northeast');
grid on;

% =========================================================================
% QUESTION 11: Standalone Closed-Loop PID Controller Simulation
% =========================================================================

% --- Target Setpoint & Retuned PID Gains ---
G_target = 80.0;    % Setpoint blood glucose (mg/dL)

P       = 0.035;    % Proportional gain (provides responsive initial delivery)
Deriv   = 0.15;     % Derivative gain (damps post-meal drop, prevents hypoglycemia)
Integer = 0.0003;   % Integral gain (eliminates offset to hit exactly 80 mg/dL)

% --- Pre-allocate Storage Arrays ---
Q_q11 = zeros(1, N); 
G_q11 = zeros(1, N); 
I_q11 = zeros(1, N);
addIn = zeros(1, N); % Tracks controller insulin infusion command

% --- Initial Diabetic Conditions ---
Q_q11(1) = 0.0; 
G_q11(1) = 130.0; 
I_q11(1) = 14.67;

% --- Tracking Variables ---
sumG = 0.0;
prev_G = G_q11(1);

% =========================================================================
% SIMULATION LOOP (EULER'S METHOD WITH PID CONTROL)
% =========================================================================
for k = 1:(N - 1)
    t = time(k);
    
    % Meal Input Rate (15g over 15 min = 1000 mg/min)
    if (t >= 0.0 && t <= 15.0)
        D = 15000.0 / 15.0;  % 1000.0 mg/min
    else
        D = 0.0;
    end
    
    % --- PID Controller Calculations (Lecture Formula) ---
    % 1. Proportional Error
    error = G_q11(k) - G_target;
    
    % 2. Derivative (Rate of Change of Glucose)
    rate_of_change = (G_q11(k) - prev_G) / dt;
    prev_G = G_q11(k);
    
    % 3. Integral Error Accumulation (Discrete Euler Sum)
    sumG = sumG + error * dt;
    
    % 4. Controller Output Formula
    u_control = P * error + Integer * sumG + Deriv * rate_of_change;
    
    % 5. Non-Negativity Cutoff (Safety Clamp)
    if u_control < 0.0
        u_control = 0.0;
    end
    
    % Scale output to model units
    addIn(k) = u_control * unit_scale;
    
    % --- Differential Equations for Diabetic System ---
    dQ = (-beta_d * Q_q11(k) + eta_d * D) / (gam_d^2 + Q_q11(k)^2);
    dG = R0_d - (E_d + S_d * I_q11(k)) * G_q11(k) + kq_d * Q_q11(k);
    dI = (Imax_d * G_q11(k)^2) / (alpha_d + G_q11(k)^2) - ki_d * I_q11(k) + addIn(k);
    
    % --- Euler Integration Step ---
    Q_q11(k+1) = Q_q11(k) + dQ * dt;
    G_q11(k+1) = G_q11(k) + dG * dt;
    I_q11(k+1) = I_q11(k) + dI * dt;
end

% Alignment for plotting
addIn(N) = addIn(N-1);

% =========================================================================
% PLOTTING
% =========================================================================
figure('Name', 'Question 11 - Closed-Loop PID Control', 'Color', [1 1 1], 'Position', [200 100 800 650]);

% Top Plot: Blood Glucose Response
subplot(2,1,1);
plot(time, G_q11, 'r-', 'LineWidth', 2); hold on;
yline(G_target, 'k--', 'Target Setpoint (80 mg/dL)', 'LineWidth', 1.5);
yline(70, 'g--', 'Hypoglycemia Threshold (70 mg/dL)', 'LineWidth', 1.2);
xlabel('Time (min)'); ylabel('G (mg/dL)');
title('Question 11: Diabetic Blood Glucose under Closed-Loop PID Control');
legend('Diabetic Glucose (PID)', 'Target (80 mg/dL)', 'Safety Limit (70 mg/dL)');
grid on; xlim([0 300]);

% Bottom Plot: Insulin Response and PID Command
subplot(2,1,2);
plot(time, I_q11, 'b-', 'LineWidth', 2); hold on;
plot(time, addIn, 'm--', 'LineWidth', 1.5);
xlabel('Time (min)'); ylabel('Concentration / Rate');
title('Plasma Insulin Concentration and PID Infusion Rate (addIn)');
legend('Plasma Insulin (I)', 'PID Insulin Command (addIn)');
grid on; xlim([0 300]);