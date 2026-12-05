"""Compatibility name: the extension module lives at ``kotoshu.kotoshu_native``.

Kept so that code written against the ``kotoshu-native`` 0.1.x wheel
(``import kotoshu_native``) keeps working after ``pip install kotoshu``.
New code should import ``kotoshu`` and use ``kotoshu.native``.
"""

from kotoshu.kotoshu_native import *  # noqa: F401,F403
from kotoshu.kotoshu_native import __doc__  # noqa: F401
