select
  d                                        as date,
  extract(year from d)                     as year,
  extract(month from d)                    as month,
  format_date('%b', d)                     as month_name,
  extract(isoweek from d)                  as iso_week,
  date_trunc(d, isoweek)                   as week_start,
  extract(month from d) between 6 and 9    as is_monsoon
from unnest(generate_date_array('2015-01-01', '2027-12-31')) as d
