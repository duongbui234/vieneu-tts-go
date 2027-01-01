package main

import (
	"context"
	"flag"
	"log/slog"
	"net"
	"net/http"
	"time"
)

const serveHelp = `Runs a server that programs for the speech API of OpenAI can use, with the base
URL http://127.0.0.1:8080/v1:

  curl http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" \
    -d '{"input": "Xin chào các bạn.", "voice": "xuan_vinh"}' -o chao.wav

  POST /v1/audio/speech   JSON with input, voice, speed, seed, ref_audio_base64, and
                          response_format, which is wav, or pcm for a stream
  POST /v1/voices/clone   a form with a name and a WAV file in the field file
  GET  /v1/voices, /v1/models, /health

It has no authentication, and by default only this computer can reach it. Ctrl-C
ends it after the running requests, for which it waits up to 10 s.
`

// shutdownGrace is how long running requests may take when the server ends.
const shutdownGrace = 10 * time.Second

func (a *app) serveCommand(flags *flag.FlagSet) func(ctx context.Context, args []string) error {
	opts := engineFlags(flags)
	addr := flags.String("addr", "127.0.0.1:8080", "`HOST:PORT` to listen on (default 127.0.0.1:8080)")
	return func(ctx context.Context, args []string) error {
		if err := noArguments(args); err != nil {
			return err
		}
		if _, _, err := net.SplitHostPort(*addr); err != nil {
			return badUsage("--addr: %v; want HOST:PORT", err)
		}
		e, err := a.openEngine(ctx, opts)
		if err != nil {
			return err
		}
		defer e.Close()
		l, err := net.Listen("tcp", *addr)
		if err != nil {
			return err
		}
		if reachable(l.Addr()) {
			slog.Warn("vieneu: anyone who can reach this address can use the server, as it has no authentication", "addr", l.Addr())
		}
		return serve(ctx, l, e, shutdownGrace)
	}
}

// reachable reports whether other computers may reach an address.
func reachable(addr net.Addr) bool {
	tcp, ok := addr.(*net.TCPAddr)
	return !ok || !tcp.IP.IsLoopback()
}

// serve answers requests until ctx is done. Then it takes no more of them, and lets the
// running ones go on for the time grace before it cancels them.
func serve(ctx context.Context, l net.Listener, svc ttsService, grace time.Duration) error {
	srv := &http.Server{
		Handler: newServerHandler(svc),
		// The handler has limits for the rest. One for a whole answer would cut off long
		// texts.
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       2 * time.Minute,
	}
	failed := make(chan error, 1)
	go func() { failed <- srv.Serve(l) }()
	slog.Info("vieneu: listening on http://" + l.Addr().String())
	select {
	case err := <-failed:
		return err
	case <-ctx.Done():
	}
	slog.Info("vieneu: shutting down")
	limit, cancel := context.WithTimeout(context.Background(), grace)
	defer cancel()
	if err := srv.Shutdown(limit); err != nil {
		return srv.Close() // which cancels the contexts of the requests
	}
	return nil
}
