import collections
import os
import glob

from apconet_packages.model_functions_inference import *


class SetupConfiguration(object):
    """input: args (Namespace)"""
    def __init__(self):
        self.model_filters = int(32)
        self.model_layers = int(15)
        self.model_type = 'inception-nl-compact-dilated'.lower()

    def view_model_type(self):
        return (self.model_layers, self.model_filters)

    def return_model(self):
        if self.model_type == 'inception-nl-compact-dilated':
            self.model = Inception1DNet_NL_compact_dilated(nlayer=self.model_layers, nfilter=self.model_filters)
            return self.model
        else:
            raise ValueError('Not supporting model type')


def load_model(model_dir, stage):
    """
    Load the model from the given directory.
    :param model_dir:str        The directory where the model is saved
    :param stage:str            The stage of the model (pretrain or finetune)
    :return:
           torch.nn.Module      The loaded model
    """

    config = SetupConfiguration()
    model0 = config.return_model()

    try:
        model_path = glob.glob(os.path.join(model_dir, 'model_min_val_loss-*'))[0]
    except IndexError:
        # Load final model if best model is not available
        model_path = os.path.join(model_dir, f'model_{stage}.pth')
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"No model found in directory: {model_dir}")

    # If GPU available, load model on GPU, else load on CPU
    if torch.cuda.is_available():
        loaded_model = torch.load(model_path)
    else:
        loaded_model = torch.load(model_path, map_location='cpu')

    # If the model is already a state_dict, load it directly, if not, extract the state_dict
    if type(loaded_model) == collections.OrderedDict:
        loaded_state_dict = loaded_model
    else:
        loaded_state_dict = loaded_model.state_dict()

    # If model was trained using DataParallel, remove the module
    try:
        model0.load_state_dict(loaded_state_dict)
        print('no dataparallel module detected')
    except RuntimeError:
        print('runtime error occured: remove dataparallel module')
        new_state_dict = OrderedDict()
        for k, v in loaded_state_dict.items():
            name = k[7:]  # remove `module.`
            new_state_dict[name] = v
        # load params
        model0.load_state_dict(new_state_dict)

    if torch.cuda.is_available():
        model = model0.cuda()
        print(f'Loaded model on GPU: {model_path}')
    else:
        model = model0.cpu()
        print(f'Loaded model on CPU: {model_path}')

    return model
