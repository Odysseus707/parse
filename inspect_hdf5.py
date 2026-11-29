import h5py
import json

print("=== HDF5 File Structure ===")

with h5py.File('/Users/vivekrai/Downloads/parse-starter/playground/test_signal.h5', 'r') as f:
    print(f'File: /Users/vivekrai/Downloads/parse-starter/playground/test_signal.h5')
    print(f'\nTop-level members ({len(list(f.keys()))}):\n')
    
    def inspect_group(group, indent=0):
        prefix = '  ' * indent
        for name, obj in group.items():
            if isinstance(obj, h5py.Dataset):
                print(f'{prefix}Dataset: {name}')
                print(f'{prefix}  Shape: {obj.shape}')
                print(f'{prefix}  DType: {obj.dtype}')
                if obj.attrs:
                    print(f'{prefix}  Attributes:')
                    for key, val in obj.attrs.items():
                        print(f'{prefix}    {key}: {val}')
            else:
                print(f'{prefix}Group: {name}')
    
    inspect_group(f)
    
print("\n=== Done ===")
