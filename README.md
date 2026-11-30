# Industrial Anomaly Detection on Sensor Data (SKAB)

Detect faults in a water-pump test rig from 8 sensor streams, using models trained **only on normal operation**. Compares Isolation Forest, a dense Autoencoder and an LSTM Autoencoder, and serves the best model in a Streamlit monitoring dashboard that replays each run and raises alarms.

## Results (SKAB, 34 experiments, 24,097 test seconds)

All three models use the same alarm rule: flag a reading when its anomaly score is above the 99th percentile of scores on normal training data.

| Model | ROC-AUC | F1 | Precision | Recall | False-positive rate |
|---|---|---|---|---|---|
| Isolation Forest | 0.732 | 0.564 | 0.749 | 0.453 | 0.180 |
| Autoencoder (PyTorch) | 0.727 | 0.718 | 0.687 | 0.752 | 0.405 |
| **LSTM Autoencoder (PyTorch)** | **0.794** | **0.787** | 0.706 | **0.889** | 0.438 |

- The **LSTM Autoencoder** ranks faults best (ROC-AUC 0.79) and catches 89% of fault seconds, because it reconstructs 30-second sequences and so detects changes in temporal patterns that single-reading models miss.
- The dense Autoencoder raised F1 over Isolation Forest mainly by flagging more readings; its ROC-AUC did not improve.

## Approach

1. **Data:** 34 SKAB experiments (valve faults and other faults), one reading per second, 8 sensors: two accelerometers, motor current, pressure, two temperatures, voltage and flow rate.
2. **Unsupervised setup:** models are trained only on each experiment's normal start-up period. Fault labels are used only for evaluation.
3. **Leak-free training split:** an initial check found 296 fault readings inside the first 400 seconds (one experiment's fault starts at second 104). The training period now ends at each experiment's first fault or at 400 seconds, whichever comes first, giving 13,304 clean training seconds.
4. **Per-experiment calibration:** each sensor is scaled with the mean and standard deviation of that experiment's own normal period, like calibrating each run against its own baseline.
5. **Models:** Isolation Forest (300 trees), a dense Autoencoder (8 → 16 → 4 → 16 → 8) and an LSTM Autoencoder (30-second windows, 32 hidden units, 8-number bottleneck), both with early stopping on held-out normal data.
6. **Threshold:** 99th percentile of anomaly scores on normal training data (no labels used).
7. **Dashboard:** Streamlit app that scores any experiment with the saved model, replays it second by second, and shows alarms, recall, false-alarm rate and detection delay. Containerised with Docker.

## Key findings

- **Distribution shift drives false alarms.** The threshold targets 1% false alarms on normal training data, but test false-positive rates were 18–44%. The rig's normal operating level drifts during a run and often settles at a new level after a fault, which the start-up period never showed.
- **Score smoothing did not help.** A 30-second rolling median of the anomaly score left the LSTM Autoencoder unchanged and increased false alarms for the other two models. This showed the false alarms are sustained shifts, not short spikes. The next step would be periodic recalibration on recent normal data.
- **Single sensors are not enough.** The vibration sensors barely change during several faults, so multivariate models that learn relationships between sensors are needed.
- **Fast detection when faults are clear.** In experiment `other/1`, the anomaly score stays near 0.6 during normal operation and rises to about 5.6 during the fault, with an alarm at the moment the fault begins.

## Project structure

```
anomaly-detection-skab/
├── app.py                    # Streamlit monitoring dashboard
├── model/
│   ├── lstm_ae.pt            # LSTM Autoencoder weights
│   ├── baseline_mean.csv     # per-experiment normal-period means
│   ├── baseline_std.csv      # per-experiment normal-period standard deviations
│   └── config.json           # sensors, window length, model settings, threshold
├── data/                     # SKAB experiments (valve1, valve2, other)
├── notebooks/
│   └── 01_anomaly_skab.ipynb # EDA, models, evaluation
├── Dockerfile
└── requirements.txt
```

## Run the dashboard

```bash
docker build -t anomaly-dashboard .
docker run -p 8501:8501 anomaly-dashboard
```

Then open **http://localhost:8501**, choose an experiment, and drag the replay slider.

## Tech stack

Python · pandas · NumPy · scikit-learn (Isolation Forest) · PyTorch (Autoencoder, LSTM Autoencoder) · Streamlit · Altair · Docker

## Dataset and licence

Data from the [Skoltech Anomaly Benchmark (SKAB)](https://github.com/waico/SKAB) by Iurii D. Katser and Vyacheslav O. Kozitsin, distributed under the GPL-3.0 licence. The `data/` folder is an unmodified copy of SKAB's `valve1`, `valve2` and `other` experiments.
