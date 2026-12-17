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

## Local source files

- Original UCI archive: `data/raw/iranian-churn-dataset.zip`
- Extracted source file: `data/raw/Customer Churn.csv`
- Archive size: 41,943 bytes
- SHA-256: `696C3A1812267980751F30D19193A1B430AC4AD76172BB089E664C96813EAD66`

The archive is preserved as downloaded. The extracted CSV is included to make inspection straightforward. The dataset license permits sharing and adaptation with appropriate attribution; cite the UCI dataset and retain this notice.

## Attribution

Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. <https://doi.org/10.24432/C5JW3Z>.

## Interpretation notes

`Customer Value` is identified by UCI as a calculated customer-value field; it is not documented as audited revenue. `Status` and `Customer Value` require definition and timing review before modeling. The available data is one customer-level table, not dated snapshots, so it does not support a multi-period temporal backtest by itself.
