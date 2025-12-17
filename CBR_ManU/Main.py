import pandas as pd
import math
import random

# Data preparation 
class DataCleaner:
    def __init__(self, dataframe):
        self.df = dataframe.copy()

    def clean_data(self):
        self.df = self.df.dropna(subset=['Nama'])
        col_name = 'Biaya Transfer'
        self.df[col_name] = self.df[col_name].astype(str).str.replace(',', '').str.replace('-', '0')
        self.df[col_name] = pd.to_numeric(self.df[col_name], errors='coerce').fillna(0)
        return self.df

# Normalisasi
class NativeNormalizer:
    def __init__(self, dataframe):
        self.df = dataframe.copy()
        menit_norm = self.df['Menit Bermain'].replace(0, 1) / 90
        self.df['Rasio_Serang'] = (self.df['Gol Sebelum Transfer'] + self.df['Assist Sebelum Transfer']) / menit_norm
        self.df['Rasio_Pertahanan'] = self.df['Clean Sheet Sebelum Transfer'] / menit_norm
        self.features = ['Biaya Transfer', 'Usia', 'Rasio_Serang', 'Rasio_Pertahanan', 'Menit Bermain']
        self.min_max_values = {}
        for feature in self.features:
            self.min_max_values[feature] = {
                'min': self.df[feature].min(),
                'max': self.df[feature].max()
            }

    def min_max_normalize(self):
        for feature in self.features:
            min_v = self.min_max_values[feature]['min']
            max_v = self.min_max_values[feature]['max']
            if max_v != min_v:
                self.df[feature] = (self.df[feature] - min_v) / (max_v - min_v)
            else:
                self.df[feature] = 0.0
        return self.df

    def transform_single(self, input_dict):
        normalized_input = input_dict.copy()
        # Handle posisi striker (CS = 0)
        if normalized_input.get('Posisi', '').lower() in ['striker', 'centre-forward', 'winger', 'forward']:
            normalized_input['Clean Sheet Sebelum Transfer'] = 0
            
        # Hitung Rasio Data Baru
        menit = normalized_input.get('Menit Bermain', 1)
        if menit == 0: menit = 1
        match_played = menit / 90
        gol = normalized_input.get('Gol Sebelum Transfer', 0)
        assist = normalized_input.get('Assist Sebelum Transfer', 0)
        cs = normalized_input.get('Clean Sheet Sebelum Transfer', 0)
        
        normalized_input['Rasio_Serang'] = (gol + assist) / match_played
        normalized_input['Rasio_Pertahanan'] = cs / match_played

        # Normalisasi
        for feature in self.features:
            min_v = self.min_max_values[feature]['min']
            max_v = self.min_max_values[feature]['max']
            val = normalized_input.get(feature, 0)
            if max_v != min_v:
                normalized_input[feature] = (val - min_v) / (max_v - min_v)
            else:
                normalized_input[feature] = 0.0
        return normalized_input

# CBR ENGINE 
class CBRNative:
    def __init__(self, data_norm, data_raw):
        self.data_norm = data_norm
        self.data_raw = data_raw

    def calculate_distance(self, case1_nums, case2_nums, weights):
        dist = 0
        for col, weight in weights.items():
            if col in case1_nums and col in case2_nums:
                diff = case1_nums[col] - case2_nums[col]
                dist += weight * (diff ** 2)
        return math.sqrt(dist)

    def retrieve(self, new_case_norm, new_case_raw, k=5):
        distances = []
        target_pos = new_case_raw['Posisi'].lower().strip()
        target_liga = str(new_case_raw.get('Liga Asal', '')).lower().strip()
        
        # Bobot
        current_weights = {
            'Usia': 0.8, 'Biaya Transfer': 0.05, 'Menit Bermain': 0.5,
            'Rasio_Serang': 10.0, 'Rasio_Pertahanan': 15.0
        }
        if 'forward' in target_pos or 'striker' in target_pos or 'winger' in target_pos:
            current_weights.update({'Rasio_Serang': 15.0, 'Rasio_Pertahanan': 1.0})
        elif 'midfield' in target_pos:
            current_weights.update({'Rasio_Serang': 12.0, 'Rasio_Pertahanan': 5.0})
        elif 'back' in target_pos or 'defender' in target_pos or 'goalkeeper' in target_pos:
            current_weights.update({'Rasio_Pertahanan': 20.0, 'Rasio_Serang': 2.0})

        for index, row in self.data_norm.iterrows():
            try:
                current_pos = str(self.data_raw.iloc[index]['Posisi']).lower().strip()
            except: current_pos = ""
            
            if target_pos != "" and (target_pos not in current_pos): continue
            
            dist = self.calculate_distance(new_case_norm, row, current_weights)
            
            try: current_liga = str(self.data_raw.iloc[index]['Liga Asal']).lower().strip()
            except: current_liga = "unknown"
            
            if target_liga != "" and target_liga == current_liga:
                dist = dist * 0.4
            
            distances.append({'index': index, 'distance': dist, 'similarity': 1 / (1 + dist)})
        
        distances.sort(key=lambda x: x['similarity'], reverse=True)
        return distances[:k]

    #Reuse
    def reuse(self, neighbors):
        if not neighbors: return "TIDAK ADA DATA", {}, []
        
        # Golden Buzzer
        top = neighbors[0]
        col_target = self.data_raw.columns[-1]
        if top['similarity'] >= 0.85:
            return self.data_raw.iloc[top['index']][col_target], {'Golden Buzzer': 1.0}, []
            
        # Weighted Voting
        vote_scores = {}
        for n in neighbors:
            idx, sim = n['index'], n['similarity']
            status = self.data_raw.iloc[idx][col_target]
            multiplier = 1.1 if status == 'Gagal' else 1.0
            score = sim * multiplier
            vote_scores[status] = vote_scores.get(status, 0) + score
            
        sorted_votes = sorted(vote_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_votes[0][0], vote_scores, sorted_votes
    
    # Retain
    def retain(self, new_data_dict, file_path='Data Transfer Man United - Data Transfer.csv'):
        try:
            # Load data lama
            df_lama = pd.read_csv(file_path)
            # Buat dataframe dari data baru
            df_baru = pd.DataFrame([new_data_dict])
            # Gabung
            df_gabung = pd.concat([df_lama, df_baru], ignore_index=True)
            # Simpan
            df_gabung.to_csv(file_path, index=False)
            return True, "Berhasil disimpan!"
        except Exception as e:
            return False, f"Gagal menyimpan: {e}"