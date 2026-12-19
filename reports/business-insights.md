# Business insights

FreshRetailNet-50K training, 2024-03-28 through 2024-05-08 inclusive. 2,100,000 store–product days from 50,000 series across 42 dates (all eligible training series). Sales below use globally normalized fulfilled quantities in [06:00,22:00), except the explicitly labeled 24-hour total. Row counts, valid selling hours and contributing entities are the denominators for daily, hourly and group measures respectively.

## Portfolio summary

The median is 0.600 normalized units and the mean is 0.871 across 2,100,000 store–product days. 6.03% record zero selling-window sales. 7,579,964 of 33,600,000 selling hours are flagged (22.56%). The early eight hours average 11.48% and the late eight 33.64%.

## How large is a typical sales day?

The median is 0.600 normalized units and the mean is 0.871 across 2,100,000 store–product days. 6.03% record zero selling-window sales.

**Possible interpretation.** High-volume observations can pull the mean upward. **Alternative explanation.** Assortment and availability both shape the distribution.

**Investigation.** Review the upper tail by item and store before selecting a baseline. **Confidence and limits.** Exact for this prefix. Unfulfilled requests are unobserved.

## When is selling activity highest?

Mean fulfilled sales per store–product hour peak at 09:00 (0.1005) and reach their minimum at 21:00 (0.0136).

**Possible interpretation.** Staff can use these hours to investigate shelf availability. **Alternative explanation.** Opening patterns, replenishment and customer timing are intertwined.

**Investigation.** Check shelf and delivery logs around these hours. **Confidence and limits.** Pooled across the selling window and all eligible dates.

## Do weekends look different?

Weekend sales average 1.033 per store–product day, versus 0.806 on weekdays. The groups contain 600,000 and 1,500,000 days.

**Possible interpretation.** Weekly timing is a candidate for future baseline comparisons. **Alternative explanation.** Holidays and promotions may differ by weekday.

**Investigation.** Compare like weekdays in the future chronological folds. **Confidence and limits.** The short history cannot establish annual seasonality.

## How much of the selling day is flagged?

7,579,964 of 33,600,000 selling hours are flagged (22.56%). The early eight hours average 11.48% and the late eight 33.64%.

**Possible interpretation.** Availability exposure varies over a day. **Alternative explanation.** Demand peaks can deplete stock and supply timing can change availability.

**Investigation.** Investigate the timing of replenishment relative to flagged periods. **Confidence and limits.** Binary records cannot resolve changes inside an hour.

## Do flags correspond to complete absence of sales?

206,403 of 7,579,964 flagged hours record positive sales (2.72%). 16,355,477 unflagged hours record zero.

**Possible interpretation.** A flag can coincide with partial fulfillment. **Alternative explanation.** The annotation time and order timestamps may differ.

**Investigation.** Ask the publisher how partial-hour depletion is encoded. **Confidence and limits.** A fully flagged day gives no direct measurement of actual demand.

## How long do uninterrupted flags last?

1,076,600 within-day runs average 7.04 hours. 107,271 cover all 16 selling hours.

**Possible interpretation.** Duration matters when designing future masking experiments. **Alternative explanation.** A closed-hour boundary truncates a longer underlying event.

**Investigation.** Use observed training run lengths to design later sensitivity tests. **Confidence and limits.** Episodes end at 22:00 for this calculation.

## Is volume concentrated in a few products?

The top 10 of 865 observed products account for 26.36% of normalized window sales. Product 4 contributes 82,362.30 across 32,886 observed days.

**Possible interpretation.** A handful of products may dominate volume-weighted metrics. **Alternative explanation.** Broader store distribution increases total volume.

**Investigation.** Compare total and per-exposure rankings side by side. **Confidence and limits.** These anonymized volumes do not measure profitability or efficiency.

## How do campaign labels relate to sales?

Mean window sales are 0.906 on activity days and 0.850 on other days. 24 discount factors exceed one, across 5 stores and 1 products.

**Possible interpretation.** Campaign periods warrant separate comparisons. **Alternative explanation.** Campaigns may target products or dates already expected to sell differently.

**Investigation.** Verify unusual price-factor definitions before interpretation. **Confidence and limits.** The observational comparison cannot isolate a promotion effect.

## Does precipitation track sales across city-dates?

Spearman correlation with mean window sales is 0.177 across 756 city-dates on 42 distinct dates.

**Possible interpretation.** Weather may help characterize context for a later test. **Alternative explanation.** City, weekday and assortment also differ. Successive days can be correlated.

**Investigation.** Inspect category-specific and within-city patterns in chronological validation. **Confidence and limits.** Repeated store-product weather readings do not provide independent replications.

## How often are sampled sales intermittent?

Of 100 sampled series, 2 meet the exploratory lumpy criteria on all dates. 12 have insufficient support under the fully stocked restriction (4,200 sample rows before filtering).

**Possible interpretation.** The availability rule changes which histories support a classification. **Alternative explanation.** Sparse sales can reflect limited availability as well as purchasing frequency.

**Investigation.** Carry support counts and compare availability cohorts in future experiments. **Confidence and limits.** Both classifications describe recorded sales in the existing seed-42 sample.
