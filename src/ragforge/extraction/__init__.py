"""Document extraction: PDF, DOCX, HTML, Markdown and text to canonical text plus layout.

Parsers run in a child process (:mod:`ragforge.extraction.runner`) that imports only this
package and the domain, so that it starts quickly and holds no credentials.
"""
