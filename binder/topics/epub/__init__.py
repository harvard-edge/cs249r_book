"""The EPUB edition: the files that go into it, and the built book."""

from binder.topics.epub import epubcheck, reader_support, source

CHECKS = (source.CHECK, reader_support.CHECK, epubcheck.CHECK)
