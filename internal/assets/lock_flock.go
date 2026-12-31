//go:build darwin || dragonfly || freebsd || linux || netbsd || openbsd

package assets

import (
	"context"
	"fmt"
	"os"
	"syscall"
	"time"
)

// acquireLock takes an exclusive flock on path, waiting until ctx ends. The
// kernel drops the lock when its holder dies, so a lock file left by a crash
// never blocks. Limits: the lock is advisory, and a network file system may not
// share it between machines.
func acquireLock(ctx context.Context, path string) (unlock func(), err error) {
	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE, 0o644)
	if err != nil {
		return nil, err
	}
	for {
		err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if err == nil {
			return func() { f.Close() }, nil
		}
		if err != syscall.EWOULDBLOCK && err != syscall.EINTR {
			f.Close()
			return nil, fmt.Errorf("lock %s: %w", path, err)
		}
		select {
		case <-ctx.Done():
			f.Close()
			return nil, ctx.Err()
		case <-time.After(100 * time.Millisecond):
		}
	}
}
