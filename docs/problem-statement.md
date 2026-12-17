# The demand that a till cannot record

**Research question.** Can accounting for stockouts improve next-day demand forecasting and inventory decisions compared with conventional historical sales forecasting?

A planner orders a perishable item before knowing tomorrow’s demand. Weekends can change shopping times, a promotion can draw purchases forward, and rain can shift orders between channels. Seasonal supply and demand can move together. A short history may capture several weekly cycles while giving little evidence about annual seasonality. Treat these effects as hypotheses to test for each product and store.

## What sales tell us

For one store, product and selling period, let `D` be the quantity customers would buy at the offered price under continuous availability, `A` the sellable stock available at the start, and `Y` recorded sales. In a simple lost-sales model,

**Observed sales = min(actual demand, available stock)**, or `Y = min(D, A)`.

This assumes a fixed assortment and price, accurate inventory, immediate fulfillment, no backorders, and no replenishment or spoilage during the period. If 12 strawberry packs are available and 12 sell, 12 is a lower bound on demand. If 17 customers each wanted one pack, five sales would be lost. The till alone cannot distinguish demand of 12 from demand of 17.

Timing changes the result. Suppose five packs sell before noon and four further shoppers leave empty-handed. A delivery of five arrives that afternoon, when only one more pack sells. The day has ten packs supplied, ten wanted and six sold. The daily minimum would predict ten sales. Hourly availability can locate the interruption, although a single flag still hides changes within an hour. Substitution, deferred purchases, reservations and returns also weaken the simplification.

## Quantities used throughout the project

| Quantity | Meaning and evidence |
| --- | --- |
| Observed sales | Fulfilled purchases recorded in the sales series. FreshRetailNet releases these on a normalized scale. |
| Actual demand | Counterfactual quantity wanted under continuous availability at the same terms. Use stocked-period sales as a proxy under the assumptions above. |
| Estimated hidden demand | Estimated additional demand during an interruption. Reconstructed total equals observed sales plus this nonnegative estimate. |
| Forecasted demand | A prediction distribution for the next local day issued at an earlier cutoff. A historical reconstruction estimates an already elapsed period. |
| Available inventory | Sellable stock at a specified time, excluding damaged, expired or reserved material. A binary availability flag supplies no quantity. |
| Excess inventory | Quantity left after demand in the decision period. Some may remain usable the next day. |
| Lost sales | Demand unfulfilled because the item was unavailable. The public data do not identify the true amount or whether the retailer retained a substitution sale. |
| Actual food waste | Product discarded or spoiled, measured from disposal records. For example, four leftover packs with three sold tomorrow and one discarded represent one pack of waste. |

The unit of decision is one store, one product and one next-day selling period. The first experiment uses normalized sales-equivalent quantities and hypothetical cost weights. A retailer would need compatible physical units, usable stock, delivery timing and cost information to act on an order. [Evaluation strategy](evaluation-strategy.md)
