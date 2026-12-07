# One-day forecasts for existing and recently introduced SKUs

For the 4800 held-out rows, boosting had weighted absolute percentage error 0.2239. Reusing sales from seven days earlier gave 0.3999. At each forecast instant both models can observe the intervening sales history. The booster also uses known promotions.

The final four SKUs appear on day 135, after the fitting window. Their first test day is day 150. Over their 960 held-out store/SKU/day rows, boosted WAPE was 0.2278 and seasonal WAPE was 0.4215. These are formerly unseen SKU codes with observed history at prediction time.

The simulated rates change for some SKUs halfway through the test. The inventory cost table varies hypothetical underforecast penalties on this same set of predictions.
