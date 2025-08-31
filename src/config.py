import yaml

def load_dataset_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    base_path = config["path"]
    train_path = f"{base_path}/{config['train']}"
    val_path = f"{base_path}/{config['val']}"
    test_path = f"{base_path}/{config['test']}"
    roi_train_path = f"{base_path}/{config['roi_train']}"
    
    class_map = config["names"]
    class_names = [class_map[i] for i in sorted(class_map)]

    return train_path, val_path, test_path, class_names, roi_train_path
