clear; close all; clc;

%% 1) Simulation setup
fs = 10;                 % Sampling rate [Hz]
dt = 1/fs;               % Time step [s]
duration = 200;          % Total time [s]
t = (0:dt:duration)';    % Time vector
N = numel(t);

% Base geodetic reference (Tehran)
base_lat = 35.6892; base_lon = 51.3890; base_alt = 100;

% Local conversion (small-angle approx)
Re = 6378137;
cos_lat = cos(base_lat * pi/180);
deg_per_m_lat = (180/pi) / Re;
deg_per_m_lon = (180/pi) / (Re * cos_lat);

%% 2) Ground-truth route in ENU
R = 150; omega = 2*pi / 180;  % one lap in ~180 s
pos_e_true = R * cos(omega * t);
pos_n_true = R * sin(omega * t);
alt_true   = base_alt + 5 * sin(omega * t / 2);

vel_e_true = gradient(pos_e_true, dt);
vel_n_true = gradient(pos_n_true, dt);
acc_e_true = gradient(vel_e_true, dt);
acc_n_true = gradient(vel_n_true, dt);

% Truth in geodetic
lat_true = base_lat + pos_n_true * deg_per_m_lat;
lon_true = base_lon + pos_e_true * deg_per_m_lon;

%% 3) GPS simulation (noise + outage)
gps_pos_noise_std_m = 3;   % pos noise ~3 m
gps_alt_noise_std_m = 2;

gps_lat = lat_true + gps_pos_noise_std_m * deg_per_m_lat * randn(N,1);
gps_lon = lon_true + gps_pos_noise_std_m * deg_per_m_lon * randn(N,1);
gps_alt = alt_true + gps_alt_noise_std_m * randn(N,1);

gps_available = t <= (duration/2);  % GPS only in first half
gps_lat(~gps_available) = NaN;
gps_lon(~gps_available) = NaN;
gps_alt(~gps_available) = NaN;

% GPS to ENU meters
gps_e_meas = (gps_lon - base_lon) ./ deg_per_m_lon;  % [m]
gps_n_meas = (gps_lat - base_lat) ./ deg_per_m_lat;  % [m]

%% 4) INS simulation (bias drift + noise → integration drift)
acc_noise_std = 0.02;           % [m/s^2]
acc_bias_drift_std = 0.0002;    % random walk per step [m/s^2]

acc_bias_e = cumsum(acc_bias_drift_std * randn(N,1));
acc_bias_n = cumsum(acc_bias_drift_std * randn(N,1));

acc_e_ins = acc_e_true + acc_bias_e + acc_noise_std * randn(N,1);
acc_n_ins = acc_n_true + acc_bias_n + acc_noise_std * randn(N,1);

% Integrate to velocities and positions (init at truth start to align early)
vel_e_ins = vel_e_true(1) + cumtrapz(t, acc_e_ins);
vel_n_ins = vel_n_true(1) + cumtrapz(t, acc_n_ins);
pos_e_ins = pos_e_true(1) + cumtrapz(t, vel_e_ins);
pos_n_ins = pos_n_true(1) + cumtrapz(t, vel_n_ins);
alt_ins   = alt_true(1)   + cumtrapz(t, 0.05*randn(N,1)); % simple vertical drift

% INS geodetic (for plots)
ins_lat = base_lat + pos_n_ins * deg_per_m_lat;
ins_lon = base_lon + pos_e_ins * deg_per_m_lon;

%% 5) Kalman filter (state: [e n ve vn])
A = [1 0 dt 0;
     0 1 0 dt;
     0 0 1  0;
     0 0 0  1];

B = [0.5*dt^2 0;
     0        0.5*dt^2;
     dt       0;
     0        dt];

H = [1 0 0 0;
     0 1 0 0];

Q = diag([0.2, 0.2, 0.5, 0.5]);                 % process noise
R = diag([gps_pos_noise_std_m^2, gps_pos_noise_std_m^2]); % measurement noise

x = [pos_e_true(1); pos_n_true(1); vel_e_true(1); vel_n_true(1)];
P = diag([10, 10, 5, 5]);

x_hist = zeros(N,4);
P_hist = zeros(4,4,N);

for k = 1:N
    % Predict
    u = [acc_e_ins(k); acc_n_ins(k)];
    x = A*x + B*u;
    P = A*P*A' + Q;

    % Update (GPS available)
    if gps_available(k) && all(~isnan([gps_e_meas(k), gps_n_meas(k)]))
        z = [gps_e_meas(k); gps_n_meas(k)];
        S = H*P*H' + R;
        K = P*H'/S;
        y = z - H*x;
        x = x + K*y;
        P = (eye(4) - K*H)*P;
    end

    x_hist(k,:) = x';
    P_hist(:,:,k) = P;
end

pos_e_kf = x_hist(:,1);
pos_n_kf = x_hist(:,2);
vel_e_kf = x_hist(:,3);
vel_n_kf = x_hist(:,4);
lat_kf = base_lat + pos_n_kf * deg_per_m_lat;
lon_kf = base_lon + pos_e_kf * deg_per_m_lon;

%% 6) Outage-aware context features
gps_flag = double(gps_available);

% Last-hold GPS E/N (keep the last valid GPS value)
gps_e_hold = gps_e_meas;
gps_n_hold = gps_n_meas;
last_e = 0; last_n = 0;
for k=1:N
    if ~isnan(gps_e_hold(k)) && ~isnan(gps_n_hold(k))
        last_e = gps_e_hold(k); last_n = gps_n_hold(k);
    else
        gps_e_hold(k) = last_e; gps_n_hold(k) = last_n;
    end
end

% Time since last GPS
time_since_gps = zeros(N,1);
last_idx = 1;
for k=1:N
    if gps_available(k)
        last_idx = k;
        time_since_gps(k) = 0;
    else
        time_since_gps(k) = (k - last_idx)*dt;
    end
end

% KF uncertainty proxy: trace of position covariance submatrix
cov_pos_trace = zeros(N,1);
for k=1:N
    Pk = P_hist(:,:,k);
    cov_pos_trace(k) = trace(Pk(1:2,1:2));
end

%% 7) LSTM residual fusion for horizontal (predict residuals of KF)
% Targets: residuals (truth - KF)
res_e_kf = pos_e_true - pos_e_kf;
res_n_kf = pos_n_true - pos_n_kf;

% Base feature matrix per time step (no raw current GPS measurements)
F = [ ...
    acc_e_ins, acc_n_ins, ...
    vel_e_ins, vel_n_ins, ...
    pos_e_ins, pos_n_ins, ...
    vel_e_kf,  vel_n_kf, ...
    pos_e_kf,  pos_n_kf, ...
    gps_flag, time_since_gps, (time_since_gps.^2), ...
    gps_e_hold, gps_n_hold, ...
    cov_pos_trace ...
    ]';  % [features x time]
numFeat = size(F,1);

% Training indices: first half
train_idx = find(t <= duration/3);

% Sequence window length
W = 20;  % 2 seconds context at 10 Hz

% Build sequences and numeric target matrix from training period
seqX = {}; Ymat = [];  % Ymat will be [2 x numObs] then transposed
for k = (min(train_idx)+W-1):max(train_idx)
    xwin = F(:, k-W+1:k);        % [features x W]
    yk = [res_e_kf(k); res_n_kf(k)]; % [2 x 1]
    seqX{end+1} = xwin;
    Ymat(:,end+1) = yk;
end

% Outage augmentation: copies with gps_flag=0 and increased time_since_gps
aug_fraction = 0.7;
M = numel(seqX);
aug_M = round(aug_fraction * M);
rng(7);
aug_ids = randperm(M, aug_M);
for ii = 1:aug_M
    idx = aug_ids(ii);
    xwin = seqX{idx};
    xaug = xwin;

    % Feature indices mapping (based on F construction)
    i_gps_flag = 11;
    i_tsg      = 12;
    i_tsg2     = 13;
    i_covtr    = 16;

    % Set gps_flag to 0 across window, increase time_since_gps smoothly
    xaug(i_gps_flag, :) = 0;
    base_tsg = xaug(i_tsg, end);
    grow = linspace(base_tsg + dt, base_tsg + dt*W, W);
    xaug(i_tsg, :)  = grow;
    xaug(i_tsg2, :) = grow.^2;

    % Increase covariance trace to reflect higher uncertainty
    xaug(i_covtr, :) = xaug(i_covtr, :) * 1.5;

    % Append augmented sample (same target)
    seqX{end+1} = xaug;
    Ymat(:,end+1) = Ymat(:,idx);
end

% Z-score normalization across training sequences
allTrain = cat(2, seqX{:});  % [features x (W*M')]
muX = mean(allTrain, 2);
stdX = std(allTrain, 0, 2) + 1e-8;
for i = 1:numel(seqX)
    seqX{i} = (seqX{i} - muX) ./ stdX;
end

% Responses must be numeric matrix [numObs x 2]
Ymat = Ymat';  % [numObs x 2]
% Ensure no NaNs in targets (defensive)
if any(isnan(Ymat), 'all')
    error('Targets contain NaNs. Check KF outputs and truth.');
end

% LSTM architecture
layers = [ ...
    sequenceInputLayer(numFeat)
    lstmLayer(96, 'OutputMode','last')
    dropoutLayer(0.3)
    fullyConnectedLayer(64)
    reluLayer
    fullyConnectedLayer(2)
    regressionLayer];

options = trainingOptions('adam', ...
    'MaxEpochs', 100, ...
    'MiniBatchSize', 64, ...
    'Shuffle','every-epoch', ...
    'GradientThreshold', 1, ...
    'Verbose', false);

% Train
net_lstm = trainNetwork(seqX, Ymat, layers, options);

%% 8) Inference: predict residuals across full duration (sliding window)
% Normalize full feature matrix
F_full = F;
for kf = 1:numFeat
    F_full(kf,:) = (F_full(kf,:) - muX(kf)) ./ stdX(kf);
end

res_e_pred = zeros(N,1);
res_n_pred = zeros(N,1);

for k = W:N
    xwin = F_full(:, k-W+1:k);  % [features x W]
    yhat = predict(net_lstm, xwin);
    res_e_pred(k) = yhat(1);
    res_n_pred(k) = yhat(2);
end

% Apply residuals to KF
pos_e_nn = pos_e_kf + res_e_pred;
pos_n_nn = pos_n_kf + res_n_pred;

% Geodetic from NN
lat_nn = base_lat + pos_n_nn * deg_per_m_lat;
lon_nn = base_lon + pos_e_nn * deg_per_m_lon;

%% 9) Altitude residual NN (MLP as vertical is simpler)
res_alt = alt_true - alt_ins;
X_alt = [pos_e_ins, pos_n_ins, vel_e_ins, vel_n_ins, acc_e_ins, acc_n_ins, ...
         gps_flag, time_since_gps, cov_pos_trace]';
Y_alt = res_alt';

% Train on first half (consistent regime)
X_alt_train = X_alt(:, train_idx);
Y_alt_train = Y_alt(:, train_idx);

% Z-score normalization
muXa = mean(X_alt_train,2); stdXa = std(X_alt_train,0,2) + 1e-8;
muYa = mean(Y_alt_train,2); stdYa = std(Y_alt_train,0,2) + 1e-8;

X_alt_train_n = (X_alt_train - muXa)./stdXa;
Y_alt_train_n = (Y_alt_train - muYa)./stdYa;

net_alt = feedforwardnet([32, 32], 'trainlm');
net_alt.trainParam.max_fail = 6;
net_alt.trainParam.epochs = 300;
net_alt.trainParam.showWindow = false;
net_alt.performParam.regularization = 5e-4;
net_alt.layers{1}.transferFcn = 'tansig';
net_alt.layers{2}.transferFcn = 'tansig';
net_alt = train(net_alt, X_alt_train_n, Y_alt_train_n);

% Predict altitude residuals full duration and correct
X_alt_n_full = (X_alt - muXa)./stdXa;
Y_alt_n_full = net_alt(X_alt_n_full);
Y_alt_full = Y_alt_n_full .* stdYa + muYa;

alt_nn = alt_ins + Y_alt_full';

%% 10) Evaluation (RMSE and split)
horiz_err = @(e_est, n_est, e_true, n_true) sqrt((e_est - e_true).^2 + (n_est - n_true).^2);

% GPS (available half)
gps_e = (gps_lon - base_lon) ./ deg_per_m_lon;
gps_n = (gps_lat - base_lat) ./ deg_per_m_lat;
gps_err = horiz_err(gps_e(gps_available), gps_n(gps_available), pos_e_true(gps_available), pos_n_true(gps_available));
rmse_gps = sqrt(mean(gps_err.^2));

% INS (full)
rmse_ins = sqrt(mean(horiz_err(pos_e_ins, pos_n_ins, pos_e_true, pos_n_true).^2));

% KF (full)
rmse_kf = sqrt(mean(horiz_err(pos_e_kf, pos_n_kf, pos_e_true, pos_n_true).^2));

% LSTM residual on KF (full)
rmse_nn = sqrt(mean(horiz_err(pos_e_nn, pos_n_nn, pos_e_true, pos_n_true).^2));

% Split RMSE
pre_idx  = t <= duration/2;
post_idx = t >  duration/2;

rmse_kf_pre  = sqrt(mean(horiz_err(pos_e_kf(pre_idx),  pos_n_kf(pre_idx),  pos_e_true(pre_idx),  pos_n_true(pre_idx)).^2));
rmse_kf_post = sqrt(mean(horiz_err(pos_e_kf(post_idx), pos_n_kf(post_idx), pos_e_true(post_idx), pos_n_true(post_idx)).^2));

rmse_nn_pre  = sqrt(mean(horiz_err(pos_e_nn(pre_idx),  pos_n_nn(pre_idx),  pos_e_true(pre_idx),  pos_n_true(pre_idx)).^2));
rmse_nn_post = sqrt(mean(horiz_err(pos_e_nn(post_idx), pos_n_nn(post_idx), pos_e_true(post_idx), pos_n_true(post_idx)).^2));

fprintf('RMSE [m]: GPS(half)=%.2f | INS=%.2f | Kalman=%.2f | NN(LSTM on KF residual)=%.2f\n', rmse_gps, rmse_ins, rmse_kf, rmse_nn);
fprintf('Split RMSE [m]: KF pre=%.2f post=%.2f | NN pre=%.2f post=%.2f\n', rmse_kf_pre, rmse_kf_post, rmse_nn_pre, rmse_nn_post);

%% 11) Plots
figure('Name','Trajectory (ENU meters)','Color','w');
plot(pos_e_true, pos_n_true, 'k-', 'LineWidth', 2); hold on;
plot(gps_e_meas, gps_n_meas, 'r.', 'MarkerSize', 8);
plot(pos_e_ins, pos_n_ins, 'b--', 'LineWidth', 1);
plot(pos_e_kf, pos_n_kf, 'c-', 'LineWidth', 2);
plot(pos_e_nn, pos_n_nn, 'g-', 'LineWidth', 2);
legend('Truth','GPS','INS','Kalman','NN LSTM residual','Location','best');
xlabel('East [m]'); ylabel('North [m]'); grid on;
title('Trajectory with GPS outage and LSTM residual fusion (KF-corrected)');

figure('Name','Latitude/Longitude','Color','w');
subplot(2,1,1);
plot(t, lat_true, 'k-', 'LineWidth', 2); hold on;
plot(t, gps_lat, 'r.', 'MarkerSize', 6);
plot(t, ins_lat, 'b--');
plot(t, lat_kf, 'c-','LineWidth',1.5);
plot(t, lat_nn, 'g-','LineWidth',1.5);
ylabel('Latitude [deg]'); grid on; legend('Truth','GPS','INS','Kalman','NN LSTM residual');
title('Latitude over time');
subplot(2,1,2);
plot(t, lon_true, 'k-', 'LineWidth', 2); hold on;
plot(t, gps_lon, 'r.', 'MarkerSize', 6);
plot(t, ins_lon, 'b--');
plot(t, lon_kf, 'c-','LineWidth',1.5);
plot(t, lon_nn, 'g-','LineWidth',1.5);
ylabel('Longitude [deg]'); xlabel('Time [s]'); grid on; legend('Truth','GPS','INS','Kalman','NN LSTM residual');
title('Longitude over time');

figure('Name','Altitude','Color','w');
plot(t, alt_true, 'k-', 'LineWidth', 2); hold on;
plot(t, gps_alt, 'r.', 'MarkerSize', 6);
plot(t, alt_ins, 'b--');
plot(t, alt_nn, 'g-','LineWidth',1.5);
legend('Truth','GPS','INS','NN Alt residual'); grid on; xlabel('Time [s]'); ylabel('Altitude [m]');
title('Altitude (NN learns vertical residual from inputs)');

% Errors over time
err_ins = horiz_err(pos_e_ins, pos_n_ins, pos_e_true, pos_n_true);
err_kf  = horiz_err(pos_e_kf,  pos_n_kf,  pos_e_true, pos_n_true);
err_nn  = horiz_err(pos_e_nn,  pos_n_nn,  pos_e_true, pos_n_true);
err_gps = horiz_err(gps_e_meas, gps_n_meas, pos_e_true, pos_n_true);

figure('Name','Horizontal error over time','Color','w');
plot(t, err_ins, 'b--'); hold on;
plot(t, err_kf,  'c-','LineWidth',1.5);
plot(t, err_nn,  'g-','LineWidth',1.5);
plot(t(gps_available), err_gps(gps_available), 'r.');
legend('INS','Kalman','NN LSTM residual','GPS (available half)','Location','best');
xlabel('Time [s]'); ylabel('Error [m]'); grid on;
title('Horizontal errors vs. ground truth');
