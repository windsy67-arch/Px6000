"""net -> C header. usage: embed.py net.nnue net_data.h  (a missing/empty net writes a 1-byte dummy; the engine then falls back to classical eval)"""
import sys, os
d = open(sys.argv[1], 'rb').read() if os.path.exists(sys.argv[1]) else b'\0'
open(sys.argv[2], 'w').write('static const unsigned char px6_net[] = {' + ','.join(str(x) for x in d) + '};\nstatic const unsigned int px6_net_len = %d;\n' % len(d))
