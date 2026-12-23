# FreshMind AI user guide

FreshMind is a historical research and decision-support workspace for fresh retail. Forecasts are for June 6, 2024, based on inputs through June 5. Quantities use normalized demand units; simulated costs and shortage probabilities describe scenario assumptions.

## Your planning workflow

1. From the homepage, review verified population statistics and methodology, then select **Get started** to register. Use an email and a password of at least 12 characters.
2. Sign in to reach **Overview**, with the published population, historical observed and reconstructed totals, recent trends, model evidence and estimated reference-scenario shortage risk.
3. Use **Demand analytics** to filter by store, product, category and historical dates through June 5. The chart distinguishes measured sales and reconstructed demand. The table shows estimated lost demand and historical stockout exposure.
4. Open **Forecasts**, search with numeric store/product identifiers, select a model or sort and paginate the bounded publication. Select a result to compare Ridge A and LSTM DL-B with calibrated intervals and data cutoffs. Ridge A predicts observed fulfilled sales; DL-B estimates latent demand using a proxy.
5. Select **Open planner**. Enter usable stock, incoming inventory, shortage/surplus penalties and relevant order constraints. Calculate the recommendation. Review feasibility, quantity, interval, expected cost and shortage risk. Compare policies using matching assumptions or request scenario sensitivity. Decimal quantities are preserved.
6. Select **Explain forecast** and load detailed attribution. Ridge effects are signed feature contributions; LSTM effects relate to the 28 historical lag positions. The model reference and fidelity diagnostics, inventory explanation and provenance are provided by the backend. Attribution describes model behavior.
7. Name and save a meaningful scenario. In **Saved scenarios**, retrieve it, update assumptions and save to recalculate, or delete it after confirmation. Saved scenarios belong to your account.
8. Review **Model performance** for development observed-sales and unflagged proxy WAPE separately and simulated policies under the displayed assumptions. Locked final evaluation is reserved.
9. Open **FreshMind Copilot** to ask evidence-grounded questions about published forecasts, methodology and inventory decisions. Use the context controls for exact numerical planning. The assistant shows source evidence, local structured results and generation availability. See the [Copilot guide](copilot-guide.md).
10. **Settings** displays your current account and expiry. Log out to revoke the session. For secure in-memory authentication, signing in again after a browser reload is expected.

The mobile navigation opens from the menu button. Tables scroll horizontally within their cards where needed. Loading and error messages report unavailable data or backend failures. If a detailed explanation fails because the worker is busy, retry once the previous request completes. The application suggests normalized order quantities and does not place supplier orders.
