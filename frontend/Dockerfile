# Stage 8 — the web app: built with Node, served by nginx, which also forwards /api
# to the backend (nginx.conf) — the production twin of the Vite dev proxy.
#
# node:24-slim (glibc), not alpine: TypeScript 7 and Vite 8 ship native binaries.
FROM node:24-slim AS build
WORKDIR /web
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM nginx:stable-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /web/dist /usr/share/nginx/html
