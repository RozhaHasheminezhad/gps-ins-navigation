# GPS/INS navigation with Kalman filtering and neural networks

**Rozha Hasheminezhad** · B.Sc. thesis in Electronic Engineering · Iran University of Science and Technology

[MATLAB script](Project_Code.m) · [Thesis in Persian (PDF)](Thesis.pdf) · [Presentation in Persian (PPTX)](Project_PP.pptx)

**How much does a position estimate drift during a 100-second GPS outage?**

An inertial navigation system (INS) keeps estimating motion when GPS disappears. Even a small accelerometer bias accumulates as the system integrates acceleration into velocity and position. I tested whether a neural network could estimate that drift by learning the errors left by a Kalman filter.

![Simulated trajectory in east and north coordinates. The GPS samples stop partway around the circle. The inertial trajectory drifts away, while the Kalman and LSTM estimates nearly overlap.](trajectory.png)

*Figure 2 from the presentation, slide 27.* The black curve shows the reference route. The cyan Kalman and green LSTM estimates stay close together in this run. Both deviate from the reference near the end. The plot alone does not establish an improvement over the Kalman filter.

## Experiment

| Stage | Implementation |
| --- | --- |
| Route | A 150 m radius circle sampled at 10 Hz for 200 s, with a sinusoidal altitude profile |
| Measurements | GPS through 100 s, then inertial measurements only. The simulated accelerometer has noise and a drifting bias. |
| Kalman filter | Estimates east and north position and velocity. After the last fix, it predicts motion without GPS updates. |
| Horizontal correction | A 96-unit LSTM uses 20 consecutive samples to estimate the difference between the true and filtered positions. |
| Altitude correction | A multilayer perceptron (MLP) with two 32-unit hidden layers estimates the difference between true and inertial altitude. |

The thesis title refers to an earlier radial basis function (RBF) approach. The slides compare that approach with later models. The included script implements the LSTM and MLP experiment. It generates its own data.

## Run in MATLAB

Use MATLAB with Deep Learning Toolbox, including `trainNetwork` and `feedforwardnet`. Download [Project_Code.m](Project_Code.m), open its folder in MATLAB and run the following commands. Save any open work first because the script clears workspace variables and closes figures.

```matlab
rng(7, 'twister')
Project_Code
```

Setting the seed before running the script controls the simulated sensor noise. The script sets its own seed later, before training data augmentation. Results may vary across environments.

## Read the results

The script plots the route, latitude and longitude, altitude, and horizontal error. In the Command Window, compare the two **post** values on the `Split RMSE` line. They measure horizontal root mean square error in metres over the same 1,000 samples after GPS loss. Lower values indicate less error. To inspect the final position error separately, run the following after the script finishes.

```matlab
[err_kf(end), err_nn(end)]  % Kalman, then Kalman + LSTM, in metres
```

The training data come from the first third of the route (`t <= duration/3`), even though GPS remains available for half the run. Augmentation changes the GPS flag, elapsed time and covariance features while retaining the original targets. This simulates some outage conditions. Testing on independent routes and sensor noise realizations would help establish whether the correction generalizes.
