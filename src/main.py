import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def loadData():
    # Load the ddataset.
    data = pd.read_csv("data/raw/diabetes (1).csv")

    # Display the first 5 rows.
    print(data.head())
    return data
    
loadData()