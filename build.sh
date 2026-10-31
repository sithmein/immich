#!/bin/bash

if [[ -z $1 ]]; then
	echo "Usage: $0 <tag>"
	exit 1
fi

VERSION=$1

docker buildx build -f machine-learning/Dockerfile --platform linux/amd64 --push --tag dreg.meinl.ddnss.ch/immich/immich-machine-learning:$VERSION  machine-learning/
docker buildx build -f machine-learning/Dockerfile --platform linux/amd64 --push --tag dreg.meinl.ddnss.ch/immich/immich-machine-learning:$VERSION-cuda --build-arg DEVICE=cuda  machine-learning/
docker buildx build -f machine-learning/Dockerfile --platform linux/aarch64 --push --tag dreg.meinl.ddnss.ch/immich/immich-machine-learning:$VERSION  machine-learning/
# The web stage runs natively on the base image of the builder stage
BASE_SERVER_DEV=$(sed -n 's/^FROM \(\S*\) AS builder$/\1/p' server/Dockerfile)
if [[ -z $BASE_SERVER_DEV ]]; then
	echo "Could not determine builder base image from server/Dockerfile"
	exit 1
fi

docker buildx build -f server/Dockerfile --platform linux/aarch64 --build-context base-server-dev-native=docker-image://$BASE_SERVER_DEV --push --tag dreg.meinl.ddnss.ch/immich/immich-server:$VERSION .

