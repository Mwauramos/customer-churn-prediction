# Data dictionary

The CSV has 13 predictor fields and one target. Header whitespace is normalized in memory to lowercase snake case; the source file is never modified. Variable meanings and temporal framing follow UCI's dataset page and should be interpreted cautiously where UCI gives only short descriptions.

| Source field | Analysis field | Type / coding | Notes |
|---|---|---|---|
| Call Failure | `call_failure` | Count | Number of call failures. |
| Complains | `complains` | Binary, 0/1 | Whether a complaint is recorded. |
| Subscription Length | `subscription_length` | Integer months | Total months of subscription as supplied. |
| Charge Amount | `charge_amount` | Ordinal integer | UCI describes 0 as lowest and 9 as highest; observed 10 values are flagged, retained, and not silently changed. |
| Seconds of Use | `seconds_of_use` | Nonnegative total | Total seconds of calls. |
| Frequency of use | `frequency_of_use` | Count | Total number of calls. |
| Frequency of SMS | `frequency_of_sms` | Count | Total number of text messages. |
| Distinct Called Numbers | `distinct_called_numbers` | Count | Distinct numbers called. |
| Age Group | `age_group` | Ordinal, 1–5 | UCI says 1 is younger and 5 older; precise age bands are not supplied here. |
| Tariff Plan | `tariff_plan` | Binary, 1/2 | 1 pay-as-you-go; 2 contractual. |
| Status | `status` | Binary, 1/2 | 1 active; 2 non-active. Timing/meaning needs caution. |
| Age | `age` | Integer | Age field as supplied; not a validated age band. |
| Customer Value | `customer_value` | Numeric calculated measure | UCI calls this calculated customer value; units and audited revenue meaning are not documented. |
| Churn | `churn` | Binary target, 0/1 | 1 churn; 0 non-churn, recorded at end of month 12 per UCI. |

UCI describes all fields except churn as aggregates over months 1–9, with months 10–12 as a planning gap. This prediction frame comes from the published documentation and cannot be independently reconstructed from the anonymous CSV.
