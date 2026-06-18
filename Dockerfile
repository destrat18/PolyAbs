# Use Ubuntu 22.04 as base image
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

# Base tools
RUN apt-get update && \
    apt-get install -y \
    python3 \
    python3-pip \
    python3-venv \
    python3-dev \
    git \
    curl \
    wget \
    vim \
    nano \
    sudo \
    build-essential \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN ln -s /usr/bin/python3 /usr/bin/python

# All system deps for Frama-C
RUN apt-get update && \
    apt-get install -y \
    opam \
    ocaml \
    ocaml-native-compilers \
    ocaml-findlib \
    m4 \
    pkg-config \
    autoconf \
    automake \
    graphviz \
    libgmp-dev \
    libzmq3-dev \
    zlib1g-dev \
    libexpat1-dev \
    bubblewrap \
    unzip \
    z3 \
    libgtk2.0-dev \
    libgnomecanvas2-dev \
    libgtksourceview-3.0-dev \
    && rm -rf /var/lib/apt/lists/*

# Create the vscode user BEFORE opam init so we can run opam as that user
ARG USERNAME=vscode
ARG USER_UID=1000
ARG USER_GID=$USER_UID

RUN groupadd --gid $USER_GID $USERNAME \
    && useradd --uid $USER_UID --gid $USER_GID -m $USERNAME \
    && echo $USERNAME ALL=\(root\) NOPASSWD:ALL > /etc/sudoers.d/$USERNAME \
    && chmod 0440 /etc/sudoers.d/$USERNAME

# Run opam init and install Frama-C AS the vscode user
# so ~/.opam belongs to vscode, not root
USER $USERNAME

RUN opam init --disable-sandboxing --yes --bare && \
    opam switch create 4.14.1 --yes && \
    eval $(opam env) && \
    opam install --yes frama-c alt-ergo

# Persist opam env in the user's shell
RUN echo 'eval $(opam env)' >> /home/$USERNAME/.bashrc && \
    echo 'eval $(opam env)' >> /home/$USERNAME/.profile

# Install Python packages as root, then switch back
USER root

WORKDIR /workspace

COPY requirements.txt .
RUN chown $USERNAME:$USERNAME requirements.txt
RUN pip3 install --no-cache-dir -r requirements.txt

USER $USERNAME