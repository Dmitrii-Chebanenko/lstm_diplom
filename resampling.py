import pandas as pd

def resample_vessel_with_nearest(vessel_data, freq='30s', max_gap_minutes=15):

    vessel_data = vessel_data.drop_duplicates(subset=['BaseDateTime']).copy()
    vessel_data = vessel_data.sort_values('BaseDateTime')
    
    if len(vessel_data) < 2:
        return pd.DataFrame()

    vessel_data = vessel_data[
        (vessel_data['SOG'].between(0, 50))
        (vessel_data['COG'].between(0, 360))
        (vessel_data['Heading'].between(0, 360))
    ]
    
    if len(vessel_data) < 2:
        return pd.DataFrame()
    
    vessel = vessel_data.set_index('BaseDateTime').copy()

    time_diff = vessel.index.to_series().diff()
    gap_threshold = pd.Timedelta(minutes=max_gap_minutes)
    segment_labels = (time_diff > gap_threshold).cumsum()
    
    segments = []
    for segment_id, segment_data in vessel.groupby(segment_labels):
        if len(segment_data) >= 2:
            segments.append(segment_data)
    
    new_segments = []
    
    for segment in segments:
        start_date = segment.index.min()
        end_date = segment.index.max()
        datetime_range = pd.date_range(
            start=start_date, 
            end=end_date, 
            freq=freq
        )
        if (end_date - start_date).total_seconds() < 30 * 30:
            continue;
        df_new = pd.DataFrame(index=datetime_range, columns=segment.columns)
        df_new['MMSI'] = segment['MMSI'].iloc[0]
        cols = ['LAT', 'LON', 'COG', 'SOG', 'Heading']
        for res_time in datetime_range:
            before_mask = segment.index <= res_time
            after_mask = segment.index >= res_time
            
            if before_mask.any() and after_mask.any():
                before_time = segment.index[before_mask][-1]
                after_time = segment.index[after_mask][0]
                
                before_data = segment.loc[before_time]
                after_data = segment.loc[after_time]
                
                if before_time == after_time:
                    df_new.loc[res_time, cols] = \
                    before_data[cols]
                    continue
                
                time_diff_before = (res_time - before_time).total_seconds()
                all_time_diff = (after_time - before_time).total_seconds()
                
                k = (time_diff_before) / (all_time_diff)

                df_new.loc[res_time, cols] = (
                    before_data[cols] + k * (after_data[cols] - before_data[cols])
                )
                
            
            elif before_mask.any():
                before_time = segment.index[before_mask][-1]
                before_data = segment.loc[before_time]
                df_new.loc[res_time, ['SOG', 'COG', 'Heading', 'LAT', 'LON']] = before_data[['SOG', 'COG', 'Heading', 'LAT', 'LON']]
            
            elif after_mask.any():
                after_time = segment.index[after_mask][0]
                after_data = segment.loc[after_time]
                df_new.loc[res_time, ['SOG', 'COG', 'Heading', 'LAT', 'LON']] = after_data[['SOG', 'COG', 'Heading', 'LAT', 'LON']]
        
        if len(df_new) > 0:
            new_segments.append(df_new)
    return new_segments