"""Runtime path helpers for multi-machine experiment orchestration."""

import os
import os.path as osp
from typing import Iterable, Optional, Tuple


DATA_ROOT_ENV = 'TCT_NGC_ROOT'
REPO_ROOT_ENV = 'YWM_ROOT'
PRETRAINED_ROOT_ENV = 'YWM_PRETRAINED_ROOT'
WORKDIR_ROOT_ENV = 'YWM_WORKDIR_ROOT'

DATA_ROOT_CANDIDATES = (
    '/root/commonfile/TCT_NGC',
    '/home1/liwenjie/TCT_NGC',
    '/root/datasets/TCT_NGC',
)


def _normalize(path: str) -> str:
    return osp.abspath(osp.expandvars(osp.expanduser(path)))


def _existing_candidates(candidates: Iterable[str]) -> Tuple[str, ...]:
    matches = []
    for candidate in candidates:
        normalized = _normalize(candidate)
        if osp.exists(normalized):
            matches.append(normalized)
    return tuple(matches)


def get_repo_root() -> str:
    env_value = os.environ.get(REPO_ROOT_ENV)
    if env_value:
        return _normalize(env_value)
    return osp.dirname(osp.abspath(__file__))


def get_data_root(strict: bool = False) -> str:
    env_value = os.environ.get(DATA_ROOT_ENV)
    if env_value:
        normalized = _normalize(env_value)
        if strict and not osp.exists(normalized):
            raise FileNotFoundError(
                f'{DATA_ROOT_ENV} points to a missing directory: '
                f'{normalized}')
        return normalized

    detected = _existing_candidates(DATA_ROOT_CANDIDATES)
    if len(detected) == 1:
        return detected[0]

    if len(detected) > 1:
        raise RuntimeError(
            'Ambiguous TCT_NGC roots detected. Set '
            f'{DATA_ROOT_ENV} explicitly. Found: '
            + ', '.join(detected))

    if strict:
        raise FileNotFoundError(
            'Unable to resolve TCT_NGC root. Set '
            f'{DATA_ROOT_ENV} or create one of: '
            + ', '.join(DATA_ROOT_CANDIDATES))

    # Keep config parsing portable on machines that have not prepared data yet.
    return _normalize(DATA_ROOT_CANDIDATES[0])


def get_pretrained_root() -> str:
    env_value = os.environ.get(PRETRAINED_ROOT_ENV)
    if env_value:
        return _normalize(env_value)
    return osp.join(get_repo_root(), 'pretrained_models')


def get_workdir_root() -> str:
    env_value = os.environ.get(WORKDIR_ROOT_ENV)
    if env_value:
        return _normalize(env_value)
    return osp.join(get_repo_root(), 'work_dirs')


def get_data_path(*parts: str) -> str:
    return osp.join(get_data_root(), *parts)


def require_data_path(*parts: str) -> str:
    return osp.join(get_data_root(strict=True), *parts)


def get_pretrained_path(*parts: str) -> str:
    return osp.join(get_pretrained_root(), *parts)


def get_workdir_path(*parts: str) -> str:
    return osp.join(get_workdir_root(), *parts)
