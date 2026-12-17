# Data source

## Dataset

- Name: Iranian Churn
- Publisher: UCI Machine Learning Repository
- Dataset ID: 563
- DOI: [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z)
- Dataset page: <https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset>
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Accessed: 2026-12-17

UCI describes 3,150 rows, each representing a customer. Features other than `Churn` aggregate data from the first nine months. The churn label records customer status at the end of month 12; months 10–12 are described as a designated planning gap. UCI reports no missing values, which this project will independently verify.

The analyzed source file matches those structural claims: it has 3,150 rows, 14 columns (13 predictors plus the target), and no missing cells. It contains 300 exact duplicate rows beyond the first. Without a customer identifier, the source cannot establish whether these rows are duplicate records or distinct customers with identical values. All rows are retained, and identical predictor profiles are grouped within a single data partition. Fourteen predictor profiles have conflicting churn labels. `Charge Amount` includes value 10 although UCI's variable note describes a range through 9; those observations are flagged and retained without recoding.

## Local source files

- Original UCI archive: `data/raw/iranian-churn-dataset.zip`
- Extracted source file: `data/raw/Customer Churn.csv`
- Archive size: 41,943 bytes
- SHA-256: `696C3A1812267980751F30D19193A1B430AC4AD76172BB089E664C96813EAD66`
- Extracted CSV SHA-256: `90D5FB6BD1630CD4DE4B4D28FCF8B4CB92A8F6AB7484605B0799D47386F7DBE1`

The archive is preserved as downloaded. The extracted CSV is included to make inspection straightforward. The hashes are for these local files; use them to verify a fresh copy before treating it as identical. The dataset license permits sharing and adaptation with appropriate attribution; cite the UCI dataset and retain this notice.

## Attribution

Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. <https://doi.org/10.24432/C5JW3Z>.

## Interpretation notes

`Customer Value` is identified by UCI as a calculated customer-value field; it is not documented as audited revenue. `Status` and `Customer Value` have brief definitions; the modeling report therefore includes a sensitivity comparison that excludes both. UCI attributes the predictor window to months 1–9, but the underlying collection cannot be independently audited here. The available data is one customer-level table, not dated snapshots, so it does not support a multi-period temporal backtest by itself.
