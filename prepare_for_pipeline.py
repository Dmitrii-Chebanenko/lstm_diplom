import numpy as np
import pandas as pd
from typing import List

def concatenate_trajectories(list_of_dfs: List[pd.DataFrame], 
                             reset_index: bool = True) -> pd.DataFrame:
    """
    Конкатенация списка траекторий с сохранением границ.
    
    """
    dfs_with_id = []
    
    for i, df in enumerate(list_of_dfs):
        df_copy = df.copy()
        
        if reset_index:
            # Сохраняем время как колонку (чтобы не потерять информацию)
            df_copy = df_copy.reset_index()
            df_copy = df_copy.rename(columns={'index': 'timestamp'})
            
        # Добавляем ID траектории
        df_copy['traj_id'] = i
        
        dfs_with_id.append(df_copy)

    full_df = pd.concat(dfs_with_id, ignore_index=True)
    
    return full_df