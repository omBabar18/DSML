import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import joblib

# Load the dataset
data = pd.read_csv('../data/transactions.csv')

# Assume the dataset has a 'transaction' column with lists of items
transactions = data['transaction'].apply(lambda x: x.split(','))

# Encode the transactions
te = TransactionEncoder()
te_ary = te.fit(transactions).transform(transactions)
df = pd.DataFrame(te_ary, columns=te.columns_)

# Apply Apriori algorithm
frequent_itemsets = apriori(df, min_support=0.5, use_colnames=True)

# Generate association rules
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)

print("Frequent Itemsets:")
print(frequent_itemsets)

print("\nAssociation Rules:")
print(rules)

# Save the rules (as a pickle or CSV)
rules.to_csv('association_rules.csv', index=False)
