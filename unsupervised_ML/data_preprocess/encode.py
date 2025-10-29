#ENCODING categorical features, then normalizing them

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder,OrdinalEncoder
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize


DF_cleaned = pd.read_csv('data_cleaned1.csv')  #reading the cleaned data
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)


#---ENCODING categorical features--
cat_features = DF_cleaned.select_dtypes(include='object').columns.to_list()
with open("cat_features.txt", "w") as f:
    f.write("\n".join(cat_features))  #writing categorical features to a text file


high_cardinality_features = [col for col in cat_features if DF_cleaned[col].nunique() > 10] #these features have to be handled to reduce dimensionality
print("High cardinality features:", high_cardinality_features)
DF_cleaned[high_cardinality_features].to_csv("high_card.csv", index=False)

#Dropping the high cardinality features for now
DF_cleaned2 = DF_cleaned.drop(columns=high_cardinality_features)

## Define which features are nominal and ordinal

nominal_features = ['Does your employer provide mental health benefits as part of healthcare coverage?',
'Do you know the options for mental health care available under your employer-provided coverage?',
'Has your employer ever formally discussed mental health (for example, as part of a wellness campaign or other official communication)?',
'Does your employer offer resources to learn more about mental health concerns and options for seeking help?',
'Is your anonymity protected if you choose to take advantage of mental health or substance abuse treatment resources provided by your employer?',
'Do you think that discussing a mental health disorder with your employer would have negative consequences?',
'Do you think that discussing a physical health issue with your employer would have negative consequences?',
'Would you feel comfortable discussing a mental health disorder with your coworkers?',
'Would you feel comfortable discussing a mental health disorder with your direct supervisor(s)?',
'Do you feel that your employer takes mental health as seriously as physical health?',
'Have you heard of or observed negative consequences for co-workers who have been open about mental health issues in your workplace?',
'Would you be willing to bring up a physical health issue with a potential employer in an interview?',
'Would you bring up a mental health issue with a potential employer in an interview?',
'Do you have a family history of mental illness?',
'Have you had a mental health disorder in the past?',
'Do you currently have a mental health disorder?',
'Have you been diagnosed with a mental health condition by a medical professional?']

ordinal_features = ['How many employees does your company or organization have?',
'If a mental health issue prompted you to request a medical leave from work, asking for that leave would be:',
'Have your previous employers provided mental health benefits?',
'Were you aware of the options for mental health care provided by your previous employers?',
'Did your previous employers ever formally discuss mental health (as part of a wellness campaign or other official communication)?',
'Did your previous employers provide resources to learn more about mental health issues and how to seek help?',
'Was your anonymity protected if you chose to take advantage of mental health or substance abuse treatment resources with previous employers?',
'Do you think that discussing a mental health disorder with previous employers would have negative consequences?',
'Do you think that discussing a physical health issue with previous employers would have negative consequences?',
'Would you have been willing to discuss a mental health issue with your previous co-workers?',
'Would you have been willing to discuss a mental health issue with your direct supervisor(s)?',
'Did you feel that your previous employers took mental health as seriously as physical health?',
'Did you hear of or observe negative consequences for co-workers with mental health issues in your previous workplaces?',
'Do you feel that being identified as a person with a mental health issue would hurt your career?',
'Do you think that team members/co-workers would view you more negatively if they knew you suffered from a mental health issue?',
'How willing would you be to share with friends and family that you have a mental illness?',
'Have you observed or experienced an unsupportive or badly handled response to a mental health issue in your current or previous workplace?',
'If you have a mental health issue, do you feel that it interferes with your work when being treated effectively?',
'If you have a mental health issue, do you feel that it interferes with your work when NOT being treated effectively?',
'Do you work remotely?']

# Ordinal encoding (define order)
size_order = [['1-5', '6-25', '26-100', '100-500', '500-1000', 'more than 1000'],
              ['very easy', 'somewhat easy', 'neither easy nor difficult', "i don't know",'somewhat difficult', 'very difficult'],
              ["no, none did", "i don't know","some did","yes, they all did"],
              ["n/a (not currently aware)","no, i only became aware later","i was aware of some","yes, i was aware of all of them"],
              ["none did","i don't know","some did","yes, they all did"],
              ["none did","some did","yes, they all did"],
              ["no","i don't know", "sometimes","yes, always"],
              ["none of them","i don't know","some of them","yes, all of them"],
              ["none of them","some of them","yes, all of them"],
              ["no, at none of my previous employers","some of my previous employers","yes, at all of my previous employers"],
              ["no, at none of my previous employers","i don't know","some of my previous employers","yes, at all of my previous employers"],
              ["none did","i don't know","some did","yes, they all did"],
              ["none of them","some of them","yes, all of them"],
              ["no, it has not","no, i don't think it would","maybe","yes, i think it would","yes, it has"],
              ["no, they do not","no, i don't think they would","maybe","yes, i think they would","yes, they do"],
              ["not applicable to me (i do not have a mental illness)","not open at all","somewhat not open","neutral","somewhat open","very open"],
              ["no","maybe/not sure","yes, i observed", "yes, i experienced"],
              ["not applicable to me", "never","rarely","sometimes","often"],
              ["not applicable to me", "never","rarely","sometimes","often"],
              ["never","sometimes","always"]
              ]  # explicit order

# Checking if all categorical features are covered
nom_ord_arr = ordinal_features + nominal_features
print(len(nom_ord_arr))
cat_features_copy = [f for f in cat_features if f not in nom_ord_arr]
print("Remaining features:", cat_features_copy) #should contain only high cardinality features



#Ordinal encoding
ord_encoder = OrdinalEncoder(categories=size_order)
DF_cleaned2[ordinal_features] = ord_encoder.fit_transform(DF_cleaned2[ordinal_features])
scaler = StandardScaler() 
DF_cleaned2[ordinal_features] = scaler.fit_transform(DF_cleaned2[ordinal_features])  #scaling ordinal features after encoding

# One-hot encoding
onehot_encoder = OneHotEncoder(drop='first', sparse_output=False)
nominal_encoded = onehot_encoder.fit_transform(DF_cleaned2[nominal_features])

# Convert to DataFrame and combine
nominal_encoded_df = pd.DataFrame(
    nominal_encoded,
    columns=onehot_encoder.get_feature_names_out(nominal_features)
)

# Combine all together
DF_encoded = pd.concat([DF_cleaned2.drop(columns=nominal_features), nominal_encoded_df], axis=1)

#---Encoding text features using SentenceTransformer---
SBERT = SentenceTransformer('all-MiniLM-L6-v2')

sentences = DF_cleaned[high_cardinality_features].astype(str).agg(" ".join, axis=1).tolist()

# Encode
high_card_encoded = SBERT.encode(sentences, show_progress_bar=True)
# Normalize each embedding vector to unit length (L2 norm = 1)
high_card_encoded_norm = normalize(high_card_encoded, norm='l2')

print("High cardinality features encoded shape:", high_card_encoded_norm)
print(np.linalg.norm(high_card_encoded_norm[1]))

#### ----Convert encoded text features to DataFrame----

# Give columns clear names
embedding_dim = high_card_encoded_norm.shape[1]
col_names = [f"{'_'.join(high_cardinality_features)}_emb_{i}" for i in range(embedding_dim)]

# Create the DataFrame
high_card_df = pd.DataFrame(high_card_encoded_norm, columns=col_names, index=DF_cleaned.index)

#---Combine all encoded features and save to CSV---
DF_final = pd.concat([DF_encoded, high_card_df], axis=1)
DF_final.to_csv('../data_cleaned_encoded.csv', index=False)

