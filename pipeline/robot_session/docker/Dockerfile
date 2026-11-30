# libfranka 0.9.2 (the last release for the Panda, system 4.2.x) + the peg search controller.
FROM ubuntu:22.04

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git ca-certificates libpoco-dev libeigen3-dev \
      python3 python3-numpy python3-matplotlib iputils-ping \
    && rm -rf /var/lib/apt/lists/*

# Examples stay on: communication_test and echo_robot_state are the first checks on the robot.
RUN git clone --recursive --branch 0.9.2 --depth 1 https://github.com/frankaemika/libfranka.git /opt/libfranka \
    && cmake -S /opt/libfranka -B /opt/libfranka/build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=ON \
    && cmake --build /opt/libfranka/build -j"$(nproc)" \
    && cmake --install /opt/libfranka/build

ENV PATH=/opt/libfranka/build/examples:$PATH
WORKDIR /ws
