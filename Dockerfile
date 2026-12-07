# check=skip=FromPlatformFlagConstDisallowed
# Python 2.7 environment for the 2016 notebooks (Theano, Lasagne, Fuel, Jupyter).
#
# Pinned to linux/amd64 because every dependency has a prebuilt Python 2.7 wheel
# there; on Apple Silicon Docker runs it under emulation, where Jupyter kernels
# hang (see "Known issues" in README.md). The full image includes g++, which
# Theano needs to compile its operations.
FROM --platform=linux/amd64 python:2.7.18-buster

# numpy goes first: Fuel's setup.py imports it while building its C extension.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir "$(grep '^numpy==' /tmp/requirements.txt)" \
 && pip install --no-cache-dir -r /tmp/requirements.txt

# The notebooks import `plot_mat` from `common.plotting`, a helper module of the
# course's assignment repository. Fetch the version from October 2015.
ARG COURSE_REPO_COMMIT=54308f7fe9c6d0c0829447213c1d354cedc01e9e
RUN mkdir -p /opt/course/common \
 && touch /opt/course/common/__init__.py \
 && curl -fsSL -o /opt/course/common/plotting.py \
      "https://raw.githubusercontent.com/janchorowski/nn_assignments/${COURSE_REPO_COMMIT}/common/plotting.py"

# float32 as on the original CUDA setup (Theano's GPU backend required it);
# project_old.ipynb mixes float32 weights with floatX inputs and fails otherwise.
ENV PYTHONPATH=/opt/course \
    FUEL_DATA_PATH=/work/data \
    THEANO_FLAGS=floatX=float32

WORKDIR /work
EXPOSE 8888
CMD ["jupyter", "notebook", "--ip=0.0.0.0", "--port=8888", "--no-browser"]
