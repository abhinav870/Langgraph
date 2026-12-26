from langgraph.store.memory import InMemoryStore

''' 
1. InMemoryStore with normal search
'''

# creating a store
store = InMemoryStore()

# creating a namespace
namespace = ("user", "u1")

# Adding memories
store.put(namespace, "1", {"data": "User likes pizza"})
store.put(namespace, "2", {"data": "User prefers dark mode"})

# another namespace
namespace2 = ("user", "u2")

# Add memories
store.put(namespace2, "1", {"data": "User likes pasta"})
store.put(namespace2, "2", {"data": "User prefers grid style navigation"})

'''RETREIVING MEMORY'''
# store.get(namespace, key)
print(store.get(namespace2, "2").value)

'''RETREIVING ALL MEMORY'''
items = store.search(namespace2) # List of objects of class Item. It contains one of the attributes as value = {'data':'......'}
# print(items)

for item in items:
    print(item.value)

