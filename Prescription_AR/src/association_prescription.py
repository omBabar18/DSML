import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

# Load the dataset
data = pd.read_csv('../data/prescriptions.csv')

# Assume the dataset has a 'drugs' column with lists of drugs
prescriptions = data['drugs'].apply(lambda x: x.split(','))

# Encode the prescriptions
te = TransactionEncoder()
te_ary = te.fit(prescriptions).transform(prescriptions)
df = pd.DataFrame(te_ary, columns=te.columns_)

# Apply Apriori algorithm
frequent_itemsets = apriori(df, min_support=0.5, use_colnames=True)

# Generate association rules
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)

print("Frequent Itemsets:")
print(frequent_itemsets)

print("\nAssociation Rules:")
print(rules)

# Save the rules
rules.to_csv('prescription_rules.csv', index=False)
