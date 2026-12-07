# The daily demand panel

Eight simulated stores carry twenty SKUs. Sixteen SKUs sell from day zero. The remaining four first sell on day 135. The first fourteen days of the panel supply sales history. Model fitting uses days 14–119, validation uses days 120–149, and testing uses days 150–179. [Generator](../experiment.py) · [Panel rows](../results/data.csv)

At each one-day forecast, both methods can observe actual demand through the previous day. Promotions are scheduled in advance. Demand is uncensored, so the comparison cannot estimate lost sales from stockouts. Four SKUs never appear during fitting, but they already have two full weeks of sales history when the test opens.

The MASE scale is the training-period mean absolute difference between today's volume and the volume seven days earlier. The cost sensitivity assigns hypothetical penalties to over- and underforecasting. There are no observed inventory costs in the fixture. Numeric store and SKU identifiers are modeling choices. [Prediction rows](../results/predictions.csv) · [Metrics](../results/metrics.json)
