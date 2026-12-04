-- int_weather_climatology
-- For each reference year Y: the probability of a rainy day in each calendar month,
-- computed ONLY from years before Y. A snapshot taken in year Y uses reference_year = Y,
-- so the model never sees rain that had not happened yet (no leakage).
with years as (
    select y as reference_year from unnest(generate_array(2016, 2030)) as y
)
select
    yr.reference_year,
    extract(month from w.date)  as month,
    avg(w.rain_day)             as p_rain_day,
    avg(w.rainfall_mm)          as avg_rainfall_mm
from years yr
join {{ ref('stg_weather') }} w
  on extract(year from w.date) < yr.reference_year
group by 1, 2
