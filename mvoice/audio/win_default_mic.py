"""Windows Core Audio default recording device switcher (zero-UAC COM IPolicyConfig).

Automatically routes Windows Default + Default Communications input device to
`CABLE Output` while Mvoice real-time voice changing is active, and restores the
user's physical microphone when stopped or when Mvoice exits.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import logging
import sys
from ctypes import POINTER, byref, c_uint, c_ulong, c_void_p, c_wchar_p

logger = logging.getLogger(__name__)

E_CAPTURE = 1  # EDataFlow.eCapture
E_CONSOLE = 0  # ERole.eConsole
E_MULTIMEDIA = 1  # ERole.eMultimedia
E_COMMUNICATIONS = 2  # ERole.eCommunications
DEVICE_STATE_ACTIVE = 0x00000001
CLSCTX_ALL = 23
STGM_READ = 0


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wt.DWORD),
        ("Data2", wt.WORD),
        ("Data3", wt.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_str(cls, s: str) -> "GUID":
        import uuid

        u = uuid.UUID(s)
        data4 = (ctypes.c_ubyte * 8)(*u.bytes[8:])
        return cls(u.fields[0], u.fields[1], u.fields[2], data4)


class PROPERTYKEY(ctypes.Structure):
    _fields_ = [("fmtid", GUID), ("pid", wt.DWORD)]


class PROPVARIANT(ctypes.Structure):
    _fields_ = [
        ("vt", wt.WORD),
        ("wReserved1", wt.WORD),
        ("wReserved2", wt.WORD),
        ("wReserved3", wt.WORD),
        ("pwszVal", c_wchar_p),
        ("pad", c_void_p),
    ]


CLSID_MMDeviceEnumerator = GUID.from_str("{BCDE0395-E52F-467C-8E3D-C4579291692E}")
IID_IMMDeviceEnumerator = GUID.from_str("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
CLSID_PolicyConfigClient = GUID.from_str("{870AF99C-171D-4F9E-AF0D-E63DF40C2BC9}")
IID_IPolicyConfig = GUID.from_str("{F8679F50-850A-41CF-9C72-430F290290C8}")
PKEY_Device_FriendlyName = PROPERTYKEY(
    GUID.from_str("{A45C254E-DF1C-4EFD-8020-67D146A850E0}"), 14
)


def _vtable_fn(obj_ptr: c_void_p, index: int, restype, *argtypes):
    vtable = ctypes.cast(obj_ptr, POINTER(POINTER(c_void_p)))[0]
    proto = ctypes.WINFUNCTYPE(restype, c_void_p, *argtypes)
    return proto(vtable[index])


def _release(ptr: c_void_p) -> None:
    if ptr and ptr.value:
        try:
            _vtable_fn(ptr, 2, c_ulong)(ptr)
        except Exception:
            pass


def _co_init() -> bool:
    if sys.platform != "win32":
        return False
    ole32 = ctypes.windll.ole32
    hr = ole32.CoInitializeEx(None, 2)  # COINIT_APARTMENTTHREADED
    return hr in (0, 1, -2147417850)  # S_OK, S_FALSE, RPC_E_CHANGED_MODE


def _get_device_id_and_name(dev_ptr: c_void_p) -> tuple[str, str]:
    ole32 = ctypes.windll.ole32
    # IMMDevice::GetId -> vtable[5]
    p_id = c_wchar_p()
    hr = _vtable_fn(dev_ptr, 5, ctypes.c_long, POINTER(c_wchar_p))(dev_ptr, byref(p_id))
    dev_id = p_id.value or "" if hr == 0 else ""
    if p_id.value:
        ole32.CoTaskMemFree(p_id)

    # IMMDevice::OpenPropertyStore -> vtable[4]
    store = c_void_p()
    hr = _vtable_fn(dev_ptr, 4, ctypes.c_long, wt.DWORD, POINTER(c_void_p))(
        dev_ptr, STGM_READ, byref(store)
    )
    name = ""
    if hr == 0 and store.value:
        try:
            pv = PROPVARIANT()
            # IPropertyStore::GetValue -> vtable[5]
            hr2 = _vtable_fn(store, 5, ctypes.c_long, POINTER(PROPERTYKEY), POINTER(PROPVARIANT))(
                store, byref(PKEY_Device_FriendlyName), byref(pv)
            )
            if hr2 == 0 and pv.vt == 31 and pv.pwszVal:  # VT_LPWSTR
                name = str(pv.pwszVal)
            ole32.PropVariantClear(byref(pv))
        finally:
            _release(store)
    return dev_id, name


def list_capture_endpoints() -> list[tuple[str, str]]:
    """Return list of active Windows capture (microphone) endpoints as (endpoint_id, friendly_name)."""
    if not _co_init():
        return []
    ole32 = ctypes.windll.ole32
    enum_ptr = c_void_p()
    hr = ole32.CoCreateInstance(
        byref(CLSID_MMDeviceEnumerator),
        None,
        CLSCTX_ALL,
        byref(IID_IMMDeviceEnumerator),
        byref(enum_ptr),
    )
    if hr != 0 or not enum_ptr.value:
        return []

    results: list[tuple[str, str]] = []
    coll_ptr = c_void_p()
    try:
        # IMMDeviceEnumerator::EnumAudioEndpoints -> vtable[3]
        hr = _vtable_fn(enum_ptr, 3, ctypes.c_long, c_uint, wt.DWORD, POINTER(c_void_p))(
            enum_ptr, E_CAPTURE, DEVICE_STATE_ACTIVE, byref(coll_ptr)
        )
        if hr != 0 or not coll_ptr.value:
            return []
        count = c_uint(0)
        # IMMDeviceCollection::GetCount -> vtable[3]
        _vtable_fn(coll_ptr, 3, ctypes.c_long, POINTER(c_uint))(coll_ptr, byref(count))
        for i in range(count.value):
            dev_ptr = c_void_p()
            # IMMDeviceCollection::Item -> vtable[4]
            if _vtable_fn(coll_ptr, 4, ctypes.c_long, c_uint, POINTER(c_void_p))(
                coll_ptr, i, byref(dev_ptr)
            ) == 0 and dev_ptr.value:
                try:
                    results.append(_get_device_id_and_name(dev_ptr))
                finally:
                    _release(dev_ptr)
    finally:
        _release(coll_ptr)
        _release(enum_ptr)
    return results


def get_default_capture_endpoint(role: int = E_CONSOLE) -> tuple[str, str] | None:
    """Return (endpoint_id, friendly_name) for the current Windows default microphone."""
    if not _co_init():
        return None
    ole32 = ctypes.windll.ole32
    enum_ptr = c_void_p()
    hr = ole32.CoCreateInstance(
        byref(CLSID_MMDeviceEnumerator),
        None,
        CLSCTX_ALL,
        byref(IID_IMMDeviceEnumerator),
        byref(enum_ptr),
    )
    if hr != 0 or not enum_ptr.value:
        return None
    dev_ptr = c_void_p()
    try:
        # IMMDeviceEnumerator::GetDefaultAudioEndpoint -> vtable[4]
        hr = _vtable_fn(enum_ptr, 4, ctypes.c_long, c_uint, c_uint, POINTER(c_void_p))(
            enum_ptr, E_CAPTURE, role, byref(dev_ptr)
        )
        if hr != 0 or not dev_ptr.value:
            return None
        return _get_device_id_and_name(dev_ptr)
    finally:
        _release(dev_ptr)
        _release(enum_ptr)


def set_default_capture_endpoint(endpoint_id: str) -> bool:
    """Set Windows Default + Default Communications recording device via IPolicyConfig."""
    if not endpoint_id or not _co_init():
        return False
    ole32 = ctypes.windll.ole32
    policy_ptr = c_void_p()
    hr = ole32.CoCreateInstance(
        byref(CLSID_PolicyConfigClient),
        None,
        CLSCTX_ALL,
        byref(IID_IPolicyConfig),
        byref(policy_ptr),
    )
    if hr != 0 or not policy_ptr.value:
        logger.warning("Failed to instantiate IPolicyConfig (hr=0x%08X)", hr & 0xFFFFFFFF)
        return False
    try:
        # IPolicyConfig::SetDefaultEndpoint -> vtable[13]
        set_fn = _vtable_fn(policy_ptr, 13, ctypes.c_long, c_wchar_p, c_uint)
        ok = True
        for role in (E_CONSOLE, E_MULTIMEDIA, E_COMMUNICATIONS):
            res = set_fn(policy_ptr, endpoint_id, role)
            if res != 0:
                ok = False
        return ok
    finally:
        _release(policy_ptr)


class DefaultMicGuard:
    """Automatically switches Windows default mic to VB-Cable Output on start, restores real mic on stop/exit."""

    def __init__(self) -> None:
        self._saved_mic_id: str = ""
        self._saved_mic_name: str = ""
        self._active: bool = False

    def activate_virtual_mic(self, fallback_real_mic_name: str = "") -> bool:
        """Switch Windows default recording device to CABLE Output and remember real mic."""
        if sys.platform != "win32":
            return False
        endpoints = list_capture_endpoints()
        cable_ep = next(
            (ep for ep in endpoints if "cable output" in ep[1].lower()),
            None,
        )
        if cable_ep is None:
            return False

        # Remember current real physical mic (never save CABLE Output as the restore target!)
        if not self._saved_mic_id:
            cur = get_default_capture_endpoint(E_CONSOLE)
            if cur and "cable output" not in cur[1].lower() and "vb-audio" not in cur[1].lower():
                self._saved_mic_id, self._saved_mic_name = cur
            else:
                # Find physical mic matching configured name or first non-virtual mic
                real_ep = next(
                    (
                        ep
                        for ep in endpoints
                        if fallback_real_mic_name
                        and fallback_real_mic_name.lower() in ep[1].lower()
                    ),
                    None,
                )
                if real_ep is None:
                    real_ep = next(
                        (
                            ep
                            for ep in endpoints
                            if "cable" not in ep[1].lower() and "vb-audio" not in ep[1].lower()
                        ),
                        None,
                    )
                if real_ep is not None:
                    self._saved_mic_id, self._saved_mic_name = real_ep

        ok = set_default_capture_endpoint(cable_ep[0])
        if ok:
            self._active = True
            logger.info(
                "Switched Windows default mic -> %s (restore target: %s)",
                cable_ep[1],
                self._saved_mic_name,
            )
        return ok

    def restore_real_mic(self, fallback_real_mic_name: str = "") -> bool:
        """Restore Windows default recording device back to the physical microphone."""
        if sys.platform != "win32":
            return False
        target_id = self._saved_mic_id
        target_name = self._saved_mic_name

        if not target_id:
            endpoints = list_capture_endpoints()
            real_ep = next(
                (
                    ep
                    for ep in endpoints
                    if fallback_real_mic_name and fallback_real_mic_name.lower() in ep[1].lower()
                ),
                None,
            )
            if real_ep is None:
                real_ep = next(
                    (
                        ep
                        for ep in endpoints
                        if "cable" not in ep[1].lower() and "vb-audio" not in ep[1].lower()
                    ),
                    None,
                )
            if real_ep is not None:
                target_id, target_name = real_ep

        if not target_id:
            return False

        ok = set_default_capture_endpoint(target_id)
        if ok:
            self._active = False
            logger.info("Restored Windows default mic -> %s", target_name)
        return ok
