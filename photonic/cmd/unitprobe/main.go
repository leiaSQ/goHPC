// Command unitprobe measures a reduced-precision unit: the time of an upload and of a
// product at a range of sizes, and the precision and repeatability of the product. It is
// the first thing to run on a device, and its "bits" and "noise" columns are the
// parameters a precision model of that device takes.
//
//	go run ./photonic/cmd/unitprobe                          # the software unit
//	go run -tags qant ./photonic/cmd/unitprobe -backend qant # a Q.ANT NPU (GOHPC_QANT_NPU picks one)
package main

import (
	"flag"
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/leiaSQ/goHPC/backend"
	"github.com/leiaSQ/goHPC/photonic"
)

func main() {
	name := flag.String("backend", "bfloat16", "registered backend whose unit is probed")
	sizes := flag.String("sizes", "16,32,64,128,256,512,1024", "matrix sizes n (n x n weights), comma separated")
	batches := flag.Int("batches", 32, "vectors per product")
	seed := flag.Uint64("seed", 1, "seed of the random operands")
	flag.Parse()

	var ns []int
	for _, f := range strings.Split(*sizes, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil || n < 1 {
			fmt.Fprintf(os.Stderr, "unitprobe: -sizes: %q is not a matrix size\n", f)
			os.Exit(2)
		}
		ns = append(ns, n)
	}
	be, err := backend.New(*name)
	if err != nil {
		fmt.Fprintln(os.Stderr, "unitprobe:", err)
		os.Exit(2)
	}
	pb, ok := be.(*photonic.Backend)
	if !ok {
		fmt.Fprintf(os.Stderr, "unitprobe: backend %q has no reduced-precision unit\n", *name)
		os.Exit(2)
	}
	err = photonic.Probe(os.Stdout, pb.Unit(), ns, *batches, *seed)
	if cerr := pb.Unit().Close(); err == nil {
		err = cerr
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "unitprobe:", err)
		os.Exit(1)
	}
}
