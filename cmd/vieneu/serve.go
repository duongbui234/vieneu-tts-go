package main

import (
	"context"
	"errors"
	"flag"
	"log/slog"
	"net"
	"net/http"
	"regexp"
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

Requests must be for an IP address, localhost, a name that ends in .localhost or the
host in --addr, or have no Host header at all. Those for other names get the status
403, as a web site could send them through your browser. If programs reach the server
by the name of a computer, a container or a proxy that passes that name on, allow it:

  vieneu serve --addr 0.0.0.0:8080 --allow-host my-pc --allow-host tts.example.com
`

// shutdownGrace is how long running requests may take when the server ends.
const shutdownGrace = 10 * time.Second

// writeBuffer is how many bytes of an answer may wait in the network, which is more than
// a second of speech. Linux has 4 MB, and lets a write that waits go on only when about a
// third of that is free. So a listener that pauses would have to take 15 s of speech
// before the server notices, and could be cut off after a pause of less than ioTimeout.
const writeBuffer = 128 << 10

func (a *app) serveCommand(flags *flag.FlagSet) func(ctx context.Context, args []string) error {
	opts := engineFlags(flags)
	addr := flags.String("addr", "127.0.0.1:8080", "`HOST:PORT` to listen on (default 127.0.0.1:8080)")
	var hosts []string
	flags.Func("allow-host", "`NAME` of another host to answer requests for, without a port; can be given more than once", func(name string) error {
		if !reHostName.MatchString(name) {
			return errors.New("want the name of a host, without a port, such as my-pc or tts.example.com")
		}
		hosts = append(hosts, name)
		return nil
	})
	return func(ctx context.Context, args []string) error {
		if err := noArguments(args); err != nil {
			return err
		}
		host, _, err := net.SplitHostPort(*addr)
		if err != nil {
			return badUsage("--addr: %v; want HOST:PORT", err)
		}
		e, err := a.openEngine(ctx, opts)
		if err != nil {
			return err
		}
		defer e.Close()
		l, err := a.listen("tcp", *addr)
		if err != nil {
			return err
		}
		if reachable(l.Addr()) {
			slog.Warn("vieneu: anyone who can reach this address can use the server, as it has no authentication", "addr", l.Addr())
		}
		return serve(ctx, l, e, shutdownGrace, append(hosts, host)...)
	}
}

// reHostName is for the names that browsers and other programs send. A name with other
// letters would never match, as it is sent in the form xn--.
var reHostName = regexp.MustCompile(`^[a-zA-Z0-9_-]+(\.[a-zA-Z0-9_-]+)*\.?$`)

// reachable reports whether other computers may reach an address.
func reachable(addr net.Addr) bool {
	tcp, ok := addr.(*net.TCPAddr)
	return !ok || !tcp.IP.IsLoopback()
}

// serve answers requests until ctx is done. Then it takes no more of them, and lets the
// running ones go on for the time grace before it cancels them. The hosts are names for
// the server, as in newServerHandler.
func serve(ctx context.Context, l net.Listener, svc ttsService, grace time.Duration, hosts ...string) error {
	srv := &http.Server{
		Handler: newServerHandler(svc, hosts...),
		// The handler has limits for the rest. One for a whole answer would cut off long
		// texts.
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       2 * time.Minute,
		ConnContext: func(ctx context.Context, c net.Conn) context.Context {
			if tcp, ok := c.(*net.TCPConn); ok {
				tcp.SetWriteBuffer(writeBuffer) // if it fails, pauses must be shorter
			}
			return ctx
		},
	}
	failed := make(chan error, 1)
	go func() { failed <- srv.Serve(l) }()
	slog.Info("vieneu: listening on http://" + l.Addr().String())
	select {
	case err := <-failed:
		srv.Close() // or the running requests would go on without it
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
