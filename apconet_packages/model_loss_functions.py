import torch


def numpy_to_torch(pred, true):
    # Convert numpy arrays to torch tensors
    if type(pred) is not torch.Tensor:
        pred = torch.from_numpy(pred)
        true = torch.from_numpy(true)
    return pred, true


def me_loss(pred, true):
    pred, true = numpy_to_torch(pred, true)
    errors = pred - true
    return torch.mean(errors), torch.std(errors), errors


def mae_loss(pred, true):
    pred, true = numpy_to_torch(pred, true)
    errors = torch.abs(pred - true)
    return torch.mean(errors), torch.std(errors), errors


def mpe_loss(pred, true):
    pred, true = numpy_to_torch(pred, true)
    errors = ((pred - true) / true) * 100
    return torch.mean(errors), torch.std(errors), errors


def mape_loss(pred, true):
    pred, true = numpy_to_torch(pred, true)
    errors = torch.abs((pred - true) / true) * 100
    return torch.mean(errors), torch.std(errors), errors


def smape_loss(pred, true):
    numpy_to_torch(pred, true)
    errors = (torch.abs(pred - true) / ((torch.abs(true) + torch.abs(pred)) / 2)) * 100
    return torch.mean(errors), torch.std(errors), errors


def mse_loss(pred, true):
    pred, true = numpy_to_torch(pred, true)
    errors = (pred - true) ** 2
    return torch.mean(errors), torch.std(errors), errors


def rmse_loss(pred, true):
    pred, true = numpy_to_torch(pred, true)
    return torch.sqrt(torch.mean((pred - true) ** 2)), None, None
