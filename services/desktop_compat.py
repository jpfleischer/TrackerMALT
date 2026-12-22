"""Publish website geometry in the original desktop table's native CRS units."""
import json
import math
import os
from affine import Affine
from rasterio.crs import CRS
from services.clickhouse import CH_DB, clickhouse_query, sql_escape
from services.geometry_validation import divider_side_sign


def desktop_geometry_record(record, grid):
    if CRS.from_user_input(record['crs']) != CRS.from_user_input(grid['crs']):
        raise ValueError('Geometry and registered map use different coordinate systems')
    scale = float(grid['unit_scale'])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Map must have valid linear units')
    inverse = ~Affine(*grid['transform'])
    row = {key:str(record[key]) for key in ('intersection_id','approach_id')}
    pairs = {}
    for kind in ('stopbar','divider'):
        values = record[kind+'_points_m']
        if len(values) != 4 or not all(math.isfinite(float(v)) for v in values):
            raise ValueError('Geometry requires two finite points per line')
        pairs[kind] = [(float(values[i]),float(values[i+1])) for i in (0,2)]
        for index, point in enumerate(pairs[kind],1):
            native = tuple(v/scale for v in point)
            pixel = inverse*native
            for axis,value,pix in zip(('x','y'),native,pixel):
                row[f'{kind}_u_{axis}{index}'] = value
                row[f'{kind}_px_{axis}{index}'] = float(pix)
    centre = tuple(sum(p[i] for p in pairs['stopbar'])/2 for i in (0,1))
    divider_side_sign(centre,*pairs['divider'])
    row['braking_window_u'] = float(os.getenv('BRAKING_WINDOW_M','80'))/scale
    return row


def sync_desktop_geometry(record, grid):
    row = desktop_geometry_record(record,grid)
    fields = [key for key in row if key not in ('intersection_id','approach_id')]
    schema = ', '.join(key+' Float64' for key in fields)
    response = clickhouse_query(f"""CREATE TABLE IF NOT EXISTS {CH_DB}.stopbar_metadata
        (intersection_id String, approach_id String, {schema}, created_at DateTime DEFAULT now())
        ENGINE=MergeTree ORDER BY (intersection_id,approach_id,created_at)""")
    response.raise_for_status()
    response = clickhouse_query(f"""SELECT * FROM {CH_DB}.stopbar_metadata
        WHERE intersection_id='{sql_escape(row['intersection_id'])}'
          AND approach_id='{sql_escape(row['approach_id'])}'
        ORDER BY created_at DESC LIMIT 1 FORMAT JSON""")
    response.raise_for_status()
    previous = response.json().get('data',[])
    if previous and all(math.isclose(float(previous[0][key]),float(row[key]),rel_tol=0,abs_tol=1e-8) for key in fields):
        return {'status':'unchanged','record':row}
    response = clickhouse_query(f'INSERT INTO {CH_DB}.stopbar_metadata FORMAT JSONEachRow\n'+json.dumps(row,allow_nan=False))
    response.raise_for_status()
    return {'status':'synced','record':row}
