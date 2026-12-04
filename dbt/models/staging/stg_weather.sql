select cast(date as date) as date, cast(rainfall_mm as float64) as rainfall_mm,
       cast(max_temp_c as float64) as max_temp_c,
       cast(rain_day as int64) as rain_day, cast(heavy_rain_day as int64) as heavy_rain_day
from {{ source('raw', 'weather_daily') }}
