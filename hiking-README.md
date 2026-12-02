# Predicting Hike Duration

Individual regression coursework using a simulated dataset of 400 day hikes on four trails around Almaty. The research question is how route distance, elevation gain, group size, pack weight, weekend status, trail, and season relate to hike duration.

The notebook creates the data reproducibly, then cleans deliberately inconsistent trail labels, imputes missing pack weights by trail median, joins trail metadata, explores distributions, compares OLS model specifications, and inspects residuals and influential observations. The outcome is right-skewed, and the log-duration model notably reduces heteroskedasticity. A held-out comparison gives the final log model MAE around 38 minutes and RMSE around 56 minutes. Because the data are simulated, these estimates should not be interpreted as real-world trail guidance.

- `analysis.ipynb`: complete analysis.
- `figB1_eda.png`: key exploratory plot.
- `figB2_diagnostics.png`: residual diagnostics.

Install packages listed in `requirements.txt`, then run the notebook from this directory.
