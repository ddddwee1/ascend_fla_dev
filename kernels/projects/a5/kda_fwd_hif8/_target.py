"""Lazy CANN SoC guard; never loads a new ACL runtime to query the target."""


def require_supported_target():
    """Call inside the input tensor's current NPU device context.

    aclrtGetSocName is the public CANN API used by the native baseline's runtime
    identity check. Require the configured library to be already mapped and use
    RTLD_NOLOAD; querying a second installation would not identify this runtime.
    Framework core counts are never interpreted as hardware/SoC evidence.
    """
    import ctypes
    import os
    from pathlib import Path
    configured = os.environ.get('ASCEND_TOOLKIT_HOME')
    if not configured:
        raise RuntimeError('HiF8 KDA: ASCEND_TOOLKIT_HOME is required for the target guard')
    try:
        root = Path(configured).resolve(strict=True)
        library = (root / 'lib64/libascendcl.so').resolve(strict=True)
        if not library.is_relative_to(root):
            raise RuntimeError('HiF8 KDA: ACL library resolves outside ASCEND_TOOLKIT_HOME')
        mapped = set()
        for line in Path('/proc/self/maps').read_text().splitlines():
            fields = line.split(maxsplit=5)
            if len(fields) == 6 and Path(fields[5]).name.startswith('libascendcl.so'):
                mapped.add(Path(fields[5]).resolve(strict=True))
        if mapped != {library}:
            raise RuntimeError('HiF8 KDA: configured ACL must be the sole already loaded ACL library')
        acl = ctypes.CDLL(str(library), mode=os.RTLD_LOCAL | os.RTLD_NOLOAD)
        acl.aclrtGetSocName.argtypes = []
        acl.aclrtGetSocName.restype = ctypes.c_char_p
        value = acl.aclrtGetSocName()
        soc = value.decode('ascii') if value else None
    except (OSError, AttributeError, UnicodeError) as exc:
        raise RuntimeError('HiF8 KDA: cannot verify the current CANN SoC') from exc
    if soc != 'Ascend950PR_957b':
        raise ValueError('HiF8 KDA: only verified target Ascend950PR_957b is supported')
    return soc


def require_configured_framework_target():
    """Check caller configuration without mutating global PyPTO target state."""
    from pypto_pro.runtime.platform import get_platform_info
    if str(get_platform_info(force_refresh=True).arch) != '3510':
        raise RuntimeError('HiF8 KDA: configure PyPTO target arch3510 before calling the operator')
