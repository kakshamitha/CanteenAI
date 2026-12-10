# Data Dictionary: hostel_synthetic.csv

**IMPORTANT: This dataset is SYNTHETIC (computer-generated). It is not real
hostel data. Results on it show how the software works, not real-world accuracy.**

| Column | Meaning | Unit / values |
|---|---|---|
| date | Calendar date | YYYY-MM-DD |
| weekday | Day of the week | Monday to Sunday |
| meal | Meal of the day | breakfast, lunch, dinner |
| is_holiday | Many students away from hostel | 1 = holiday, 0 = normal |
| students_present | Residents present at that meal | number of students |
| menu_item | Menu served | text |
| meals_consumed | Meals actually eaten (TARGET to predict) | number of meals |
| meals_prepared | Meals cooked by the mess | number of meals |
| leftovers | prepared minus consumed (0 if negative) | number of meals |
| shortage | consumed minus prepared (0 if negative) | number of meals |
| data_source | Where the data came from | always "synthetic" |

Generated with random seed 42, 300 residents, 180 days from 2026-04-01.
Assumption: the mess cooks a habit-based quantity and does not know the exact
attendance in advance.