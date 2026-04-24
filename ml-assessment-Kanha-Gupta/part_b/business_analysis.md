# Business Case Analysis

## B1. Problem Formulation

### (a) ML formulation

This can be formulated as a **supervised machine learning regression problem**.

- **Target variable:** `items_sold`
- **Candidate input features:** `store_id`, `store_size`, `location_type`, `promotion_type`, `competition_density`, month, year, weekend indicator, festival indicator, local footfall, customer demographics, lagged sales, and any other store-month context available before the promotion decision is made
- **Unit of prediction:** one store in one month under a given promotion

This is a regression problem because the business wants to predict a **numeric continuous outcome**: how many items will be sold. It is supervised learning because historical examples already exist where the inputs are known and the resulting `items_sold` value is observed. Once the model can estimate expected sales for each promotion choice, the business can score all five promotion options for a future store-month and pick the one with the highest predicted outcome.

### (b) Why `items_sold` is a better target than total sales revenue

Using `items_sold` is more reliable here because the business question is specifically about **promotion effectiveness in driving volume**. Revenue can move for reasons that are not caused by the promotion itself, such as:

- different selling prices across product mixes
- premium versus budget inventory in a given month
- markdown depth affecting price per item
- basket composition changes that inflate revenue without increasing unit movement

By contrast, `items_sold` is a cleaner measure of whether the promotion actually increased purchasing volume. That makes it a better target if the goal is to decide which promotion gets more units out the door.

The broader principle is that in real-world ML projects, the target variable should be chosen to match the **true business objective** as directly as possible. A target that is easy to measure but only loosely related to the decision can produce a model that optimizes the wrong behavior.

### (c) Better strategy than one global model

Instead of using one single global model for all 50 stores, a better approach is a **segmented or hierarchical modeling strategy**.

One practical option is:

1. Group stores into meaningful segments such as urban, semi-urban, and rural, possibly combined with store size.
2. Train separate promotion-response models for each segment, or use a hierarchical model with store-level and segment-level effects.
3. Score each promotion within the relevant segment model rather than assuming the same response pattern everywhere.

This is better because stores in different locations can react very differently to the same promotion. For example, a BOGO offer may work well in large urban stores with heavy traffic, while loyalty points may work better in stores with more repeat customers. A single global model can average those differences away and miss important local behavior. A segmented strategy keeps the model closer to how the business actually operates.

## B2. Data and EDA Strategy

### (a) How to join the four raw tables

I would first define the modeling grain as:

**One row = one store for one month under one promotion context**

That grain matches the business decision, because the company wants to choose a promotion for each store each month.

#### Step 1: Start from the transactions table

The transactions table is usually the most granular source, likely at the transaction or receipt level. Before modeling, I would aggregate it up to the store-month level. Example monthly aggregates would include:

- total `items_sold`
- total revenue
- number of transactions
- average basket value
- average items per transaction

#### Step 2: Join store attributes

Join the aggregated transaction table to the **store attributes** table using:

- `store_id`

This adds stable store context such as:

- store size
- location type
- local competition density
- customer demographic descriptors

#### Step 3: Join promotion details

Join the aggregated store-month data to the **promotion details** table using something like:

- `store_id`
- promotion start/end dates or a month key

If promotions are recorded at the campaign level, I would map each store-month to the promotion active during that period. If multiple promotions occurred in one month, I would either:

- create one row per store-month-promotion window, or
- aggregate to the dominant promotion for that month if the business rule requires one promotion recommendation per month

#### Step 4: Join calendar data

Join the **calendar** table using the transaction date or month key. The calendar table would add:

- weekend flags
- festival flags
- month-end indicators
- seasonality markers

After that, I would aggregate calendar effects to the same store-month grain, for example:

- number of weekend days in the month
- whether a major festival occurred in the month
- number of festival days

#### Final modeling dataset

The final table should be a **store-month level modeling dataset** containing:

- target: `items_sold`
- store descriptors
- promotion applied
- calendar signals
- competition and demographic context
- lagged and rolling historical sales features if available

This grain is appropriate because it lines up directly with the future decision the business wants to automate.

### (b) EDA to perform before modeling

Before building a model, I would run EDA to understand promotion lift, store heterogeneity, missing data, and time patterns.

#### 1. Promotion performance comparison

- **Chart:** boxplot or violin plot of `items_sold` by `promotion_type`
- **What to look for:** whether some promotions consistently drive higher volume, and whether variance differs across promotion types
- **How it affects modeling:** if promotion performance is highly variable, I would expect interactions between promotion type and store characteristics to matter

#### 2. Sales by store segment

- **Chart:** grouped bar chart or boxplot of `items_sold` by `location_type` and `store_size`
- **What to look for:** whether urban/rural stores or large/small stores have different sales baselines
- **How it affects modeling:** strong differences would support segmented models or interaction features such as `promotion_type x location_type`

#### 3. Time-series trend and seasonality analysis

- **Chart:** monthly line chart of total `items_sold`, possibly split by promotion type or location
- **What to look for:** seasonality, festival spikes, trend shifts, and recency effects
- **How it affects modeling:** I would engineer month, quarter, festival, lag, and rolling features, and I would use a temporal train-test split instead of a random split

#### 4. Correlation and numeric feature relationships

- **Chart:** correlation heatmap for numeric variables and scatter plots for variables such as competition density, footfall, and items sold
- **What to look for:** strong relationships, redundancy, and potential nonlinear effects
- **How it affects modeling:** this would help choose between linear models and tree-based models, and would guide which variables need scaling or interaction terms

#### 5. Missing-value analysis

- **Chart:** missingness table or heatmap
- **What to look for:** whether missingness is isolated, systematic by store type, or concentrated in certain months
- **How it affects modeling:** systematic missingness may require imputation flags or a deeper data-quality fix instead of simple filling

#### 6. Promotion exposure distribution

- **Chart:** count plot of promotion versus no-promotion periods
- **What to look for:** imbalance between promoted and non-promoted observations
- **How it affects modeling:** if one class dominates, I would be careful that the model does not simply learn the baseline and underperform on actual promotion-response prediction

### (c) Effect of 80% no-promotion observations

If 80% of transactions happened without any promotion, the model may become biased toward predicting the baseline no-promotion pattern very well while learning much less about how specific promotions change demand. In practice, it may underestimate promotion effects or fail to distinguish between the five promotion types clearly.

To address this, I would:

- check promotion representation at the store-month level, not just raw transaction level
- use stratified analysis to ensure each promotion type is evaluated fairly
- consider reweighting or sampling approaches so promoted periods are not drowned out
- create explicit promotion versus no-promotion indicators and promotion interaction features
- evaluate model performance separately on promoted and non-promoted periods

The key idea is to prevent the model from becoming excellent at predicting normal months while remaining weak at the specific promotion decision the business actually cares about.

## B3. Model Evaluation and Deployment

### (a) Train-test split and evaluation metrics

Since the data is monthly, store-level, and spans three years, I would use a **time-based split**, not a random split.

A good setup would be:

- train on the earliest period, for example the first 24 months
- validate on the next 6 months
- test on the final 6 months

If I want a more robust estimate, I would use **rolling or expanding time-based validation**, where the model is repeatedly trained on past months and tested on later months.

#### Why random split is inappropriate

A random split would mix earlier and later months together, which creates leakage from the future into the training data. In this problem, seasonality, festivals, competition, and promotion strategy all evolve over time. If December 2025 records appear in training while March 2025 records appear in test, the evaluation will look better than the model would perform in a real forward-looking deployment.

The business decision is made at the start of a future month, so the model should always be evaluated on later periods than the ones it trained on.

#### Evaluation metrics

I would use a combination of:

- **MAE (Mean Absolute Error):** shows the average absolute mistake in units sold. This is easy for the business to understand because it answers, "On average, how many items are we off by per store-month?"
- **RMSE (Root Mean Squared Error):** penalizes larger misses more heavily than MAE. This is useful when large forecasting mistakes are especially costly, such as underestimating demand for a major promotion month.
- **R-squared:** shows how much of the variation in `items_sold` the model explains. It is useful as a summary measure, but it is less operationally intuitive than MAE or RMSE.

For this business problem, MAE is often the most interpretable operational metric, while RMSE is important because a few large misses can lead to poor promotion decisions, inventory issues, or missed sales.

### (b) Explaining why recommendations differ by month for the same store

If the model recommends **Loyalty Points Bonus** for Store 12 in December and **Flat Discount** for Store 12 in March, I would explain that the recommendation is based on the **full context**, not only the store identity.

The store is the same, but the input conditions may be different across the two months:

- December may include festival effects, holiday shopping behavior, and higher natural demand
- March may have lower seasonal demand or different competitive pressure
- month-related features may interact with promotion type in the model

#### How I would investigate this

1. Compare the feature values for Store 12 in December versus March.
2. Review global feature importance to see whether month, festival indicators, competition, or promotion-related variables are among the strongest drivers.
3. Use local explanation methods such as SHAP values or per-prediction feature contributions to show why the predicted sales differ for each promotion option in each month.
4. Score all five promotions for both months and compare the predicted `items_sold` under each option.

#### How I would communicate it to marketing

I would show a simple table like this:

| Store | Month | Promotion | Predicted items sold | Main drivers |
| --- | --- | --- | --- | --- |
| 12 | December | Loyalty Points Bonus | higher | festival season, strong repeat-customer behavior, already high baseline demand |
| 12 | March | Flat Discount | higher | lower natural demand, price sensitivity, need for stronger short-term lift |

That makes it clear that the model is not contradicting itself. It is reacting to changing monthly conditions around the same store.

### (c) End-to-end deployment process

The model should be deployed as a **monthly scoring pipeline**.

#### 1. Save the trained model

After training, I would save the full preprocessing-and-model pipeline as one artifact using a tool such as:

- `joblib`
- `pickle`

Saving the whole pipeline is important because it preserves:

- feature transformations
- encoders
- scalers
- the trained prediction model

This avoids inconsistencies between training and production preprocessing.

#### 2. Prepare new monthly input data

At the start of each month:

1. collect the latest store attributes, calendar flags, competition context, and any lagged sales features
2. build one candidate row per store per promotion option
3. apply the same feature engineering steps used during training
4. feed those rows into the saved pipeline
5. generate predicted `items_sold` for each promotion option
6. choose the promotion with the highest predicted value for each store

Because the model is already trained and saved, this is only a **scoring job**, not a retraining job.

#### 3. Deliver recommendations

The output should be a monthly recommendation table such as:

- store_id
- month
- recommended promotion
- predicted items sold
- confidence or explanation notes

This can be pushed to a dashboard, a CSV export, or a planning system used by the marketing team.

#### 4. Monitoring after deployment

I would monitor three main areas:

##### Data quality monitoring

- missing values
- unseen promotion or category values
- sudden shifts in feature distributions

##### Prediction monitoring

- average predicted `items_sold`
- spread of predictions by store type and month
- whether the model is always choosing the same promotion too often

##### Performance monitoring

Once actual monthly outcomes arrive, compare predictions to real `items_sold` using:

- MAE
- RMSE
- segment-level error by location type, store size, and promotion type

#### 5. Detecting degradation and retraining

Retraining should be triggered when:

- forecast error rises materially over recent months
- data drift appears in important features
- promotion behavior changes because of new campaigns or customer shifts
- certain store segments consistently underperform

A practical policy would be:

- monitor performance every month
- retrain on a scheduled basis such as quarterly
- retrain earlier if drift or error crosses a defined threshold

This keeps the recommendation system current without forcing a full retrain every time the business wants a new monthly recommendation.
