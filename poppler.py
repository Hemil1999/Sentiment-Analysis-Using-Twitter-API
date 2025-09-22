textOut = new TextOutputDev(textFileName->getCString(), …)

 // Create a TextOutputDev which will write to a generic stream. …
   TextOutputDev(TextOutputFunc func, void *stream, …);

void outputToStream(void *outputStream, const char *text, int len) {
      ((std::stringbuf *)outputStream)->sputn(text, len);
    }

std::string extract(std::string pdf_path) {
     std::stringstream ss;
     std::stringbuf *outputStream = ss.rdbuf();
     int exitCode = _extract(pdf_path.c_str(), outputStream);
     if (exitCode) {
       return std::string("ERROR!");
     }
     else {
       return ss.str();
     }
   }

std::string extract(std::string pdf_path);

std::string extract(std::string pdf_path);
pdf2text_extract.cpp.

from libcpp.string cimport string
   
cdef extern from "pdf2text_extract.hpp":
       cpdef string extract(string pdf_path)

from distutils.core import setup
from distutils.extension import Extension
from Cython.Build import cythonize
setup(
       name = 'Python PDF2Text Extension',
       ext_modules = cythonize([
           Extension("pdf2text", # extension name must be the same as .pyx filename
           # But don't name any of your .cpp files the same as your extension name!
           # If your .pyx file has the same name as a .cpp file, Cython will overwrite
           # the .cpp file when it compiles your Cython code to C++!
           sources=["pdf2text.pyx", "pdf2text_extract.cpp"],
           # system installation of poppler headers (Ubuntu 14.04):
           include_dirs=[
             "/usr/include/poppler",
           ],
           libraries=[
             "poppler",
           ],
           language="c++",)
         ]),
       )
